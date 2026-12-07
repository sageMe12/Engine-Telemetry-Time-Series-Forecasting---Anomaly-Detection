%% Engine Telemetry Time-Series Forecasting & Anomaly Detection (MATLAB Reference)
% Self-contained reference implementation providing parity with the Python
% pipeline on the same CSV schema:
%   timestamp, engine_id, rpm, coolant_temp, exhaust_temp, oil_pressure,
%   boost_pressure, co2_emission, nox_emission
%
% Usage:
%   Run directly in MATLAB from the repository root or matlab/ folder:
%       >> engine_telemetry_analysis
%   Or pass custom CSV path / horizon:
%       >> engine_telemetry_analysis('data/synthetic_engine_telemetry.csv', 5)

function engine_telemetry_analysis(dataPath, forecastHorizon)
    if nargin < 1 || isempty(dataPath)
        if isfile(fullfile('data', 'synthetic_engine_telemetry.csv'))
            dataPath = fullfile('data', 'synthetic_engine_telemetry.csv');
        else
            dataPath = fullfile('..', 'data', 'synthetic_engine_telemetry.csv');
        end
    end
    if nargin < 2 || isempty(forecastHorizon)
        forecastHorizon = 5;
    end

    if ~isfile(dataPath)
        error('Telemetry CSV not found at: %s. Run Python CLI with --generate-data first.', dataPath);
    end

    outputDir = 'outputs';
    if ~isfolder(outputDir) && isfolder(fullfile('..', 'outputs'))
        outputDir = fullfile('..', 'outputs');
    elseif ~isfolder(outputDir)
        mkdir(outputDir);
    end

    %% 1. Configuration (mirrors src/config.py)
    sensorCols = {'rpm', 'coolant_temp', 'exhaust_temp', 'oil_pressure', ...
                  'boost_pressure', 'co2_emission', 'nox_emission'};
    targetCols = {'exhaust_temp', 'coolant_temp', 'nox_emission', 'co2_emission'};

    % Physical bounds [min, max] matching PHYSICAL_BOUNDS in src/config.py
    bounds = containers.Map(sensorCols, { ...
        [0, 7500], [-20, 145], [20, 1100], [0, 1000], ...
        [50, 350], [0, 2500], [0, 3000] ...
    });

    rollingWindows = [5, 15, 60];
    lagSteps       = [1, 3, 5, 15];
    emaSpans       = [5, 15, 60];
    deltaSteps     = [1, 5, 15];

    trainRatio = 0.70;
    valRatio   = 0.15;
    ridgeAlpha = 15.0;
    residZThresh   = 3.0;
    rollingZThresh = 2.5;
    driftWin       = 15;
    driftMinCount  = 8;

    %% 2. Load Telemetry CSV
    fprintf('[MATLAB] Loading telemetry from %s...\n', dataPath);
    opts = detectImportOptions(dataPath);
    opts = setvartype(opts, 'engine_id', 'string');
    rawTbl = readtable(dataPath, opts);

    if ~isdatetime(rawTbl.timestamp)
        rawTbl.timestamp = datetime(string(rawTbl.timestamp), ...
            'InputFormat', 'yyyy-MM-dd HH:mm:ss', 'Format', 'yyyy-MM-dd HH:mm:ss');
    end

    engineIds = unique(rawTbl.engine_id, 'stable');

    X_train_all = []; Y_train_all = [];
    X_val_all   = []; Y_val_all   = [];
    X_test_all  = []; Y_test_all  = [];
    meta_test_ts  = datetime.empty(0, 1);
    meta_test_eng = strings(0, 1);

    %% 3. Per-Engine Preprocessing, Feature Extraction & Leak-Free Splits
    for eIdx = 1:numel(engineIds)
        engId = engineIds(eIdx);
        engTbl = rawTbl(rawTbl.engine_id == engId, :);
        engTbl = sortrows(engTbl, 'timestamp');

        % Physical clamping & causal forward-fill onto regular 1-second grid
        tt = table2timetable(engTbl(:, [{'timestamp'}, sensorCols]), 'RowTimes', 'timestamp');
        tt = retime(tt, 'regular', 'previous', 'TimeStep', seconds(1));

        for sIdx = 1:numel(sensorCols)
            col = sensorCols{sIdx};
            lim = bounds(col);
            vals = double(tt.(col));
            vals = min(max(vals, lim(1)), lim(2));
            vals = fillmissing(vals, 'previous');
            tt.(col) = single(vals);
        end

        % Drop any leading NaNs
        validRaw = all(~ismissing(tt{:, sensorCols}), 2);
        tt = tt(validRaw, :);
        nRows = height(tt);

        % Vectorized causal rolling features (single / float32 compatible)
        featList = {};
        featNames = {};
        epsVal = 1e-5;

        for sIdx = 1:numel(sensorCols)
            col = sensorCols{sIdx};
            x = double(tt.(col));
            featList{end+1} = single(x); %#ok<AGROW>
            featNames{end+1} = col; %#ok<AGROW>

            for w = rollingWindows
                rMean = movmean(x, [w - 1, 0], 'Endpoints', 'shrink');
                rStd  = movstd(x, [w - 1, 0], 1, 'Endpoints', 'shrink');
                rMin  = movmin(x, [w - 1, 0], 'Endpoints', 'shrink');
                rMax  = movmax(x, [w - 1, 0], 'Endpoints', 'shrink');
                rZ    = (x - rMean) ./ max(rStd, epsVal);

                featList(end+1:end+5) = {single(rMean), single(rStd), single(rMin), single(rMax), single(rZ)}; %#ok<AGROW>
                featNames(end+1:end+5) = { ...
                    sprintf('%s_roll_mean_%d', col, w), ...
                    sprintf('%s_roll_std_%d', col, w), ...
                    sprintf('%s_roll_min_%d', col, w), ...
                    sprintf('%s_roll_max_%d', col, w), ...
                    sprintf('%s_roll_z_%d', col, w) ...
                }; %#ok<AGROW>
            end

            for sp = emaSpans
                alpha = 2.0 / (sp + 1.0);
                ema = zeros(nRows, 1);
                ema(1) = x(1);
                for t = 2:nRows
                    ema(t) = alpha * x(t) + (1.0 - alpha) * ema(t - 1);
                end
                featList{end+1} = single(ema); %#ok<AGROW>
                featNames{end+1} = sprintf('%s_ema_%d', col, sp); %#ok<AGROW>
            end

            for lg = lagSteps
                lagged = [nan(lg, 1); x(1:end - lg)];
                featList{end+1} = single(lagged); %#ok<AGROW>
                featNames{end+1} = sprintf('%s_lag_%d', col, lg); %#ok<AGROW>
            end

            for st = deltaSteps
                delt = [nan(st, 1); (x(1 + st:end) - x(1:end - st)) / st];
                featList{end+1} = single(delt); %#ok<AGROW>
                featNames{end+1} = sprintf('%s_delta_%d', col, st); %#ok<AGROW>
            end
        end

        X_eng = horzcat(featList{:});

        % Build future targets at t + forecastHorizon
        Y_eng = nan(nRows, numel(targetCols), 'single');
        for tIdx = 1:numel(targetCols)
            tCol = targetCols{tIdx};
            yVec = single(tt.(tCol));
            Y_eng(1:end - forecastHorizon, tIdx) = yVec(1 + forecastHorizon:end);
        end

        validMask = all(~isnan(X_eng), 2) & all(~isnan(Y_eng), 2);
        X_eng = X_eng(validMask, :);
        Y_eng = Y_eng(validMask, :);
        ts_eng = tt.timestamp(validMask);

        nValid = size(X_eng, 1);
        trainEnd = floor(nValid * trainRatio);
        valStart = trainEnd + forecastHorizon + 1;
        valEnd   = valStart + floor(nValid * valRatio) - 1;
        testStart = valEnd + forecastHorizon + 1;

        X_train_all = [X_train_all; X_eng(1:trainEnd, :)]; %#ok<AGROW>
        Y_train_all = [Y_train_all; Y_eng(1:trainEnd, :)]; %#ok<AGROW>

        X_val_all   = [X_val_all; X_eng(valStart:valEnd, :)]; %#ok<AGROW>
        Y_val_all   = [Y_val_all; Y_eng(valStart:valEnd, :)]; %#ok<AGROW>

        X_test_all  = [X_test_all; X_eng(testStart:end, :)]; %#ok<AGROW>
        Y_test_all  = [Y_test_all; Y_eng(testStart:end, :)]; %#ok<AGROW>

        meta_test_ts  = [meta_test_ts; ts_eng(testStart:end)]; %#ok<AGROW>
        meta_test_eng = [meta_test_eng; repmat(engId, nValid - testStart + 1, 1)]; %#ok<AGROW>
    end

    fprintf('[MATLAB] Features: %d | Splits (train/val/test): %d / %d / %d\n', ...
        size(X_train_all, 2), size(X_train_all, 1), size(X_val_all, 1), size(X_test_all, 1));

    %% 4. Baseline Ridge Regression (Closed-Form Multi-Target, Base MATLAB)
    tic;
    muX = mean(double(X_train_all), 1);
    sigX = std(double(X_train_all), 0, 1);
    sigX(sigX < 1e-6) = 1.0;

    Z_tr = (double(X_train_all) - muX) ./ sigX;
    Z_va = (double(X_val_all)   - muX) ./ sigX;
    Z_te = (double(X_test_all)  - muX) ./ sigX;

    muY = mean(double(Y_train_all), 1);
    Yc_tr = double(Y_train_all) - muY;

    p = size(Z_tr, 2);
    W = (Z_tr' * Z_tr + ridgeAlpha * eye(p)) \ (Z_tr' * Yc_tr);
    trainTimeS = toc;

    tic;
    Y_val_pred  = Z_va * W + muY;
    Y_test_pred = Z_te * W + muY;
    inferLatencyMsPerSample = (toc * 1000.0) / max(size(Z_te, 1), 1);

    %% 5. Evaluate Metrics (MAE, RMSE, MAPE)
    testErr = double(Y_test_all) - Y_test_pred;
    maePerTarget  = mean(abs(testErr), 1);
    rmsePerTarget = sqrt(mean(testErr .^ 2, 1));
    mapePerTarget = mean(abs(testErr) ./ max(abs(double(Y_test_all)), 1e-3), 1) * 100.0;

    metricsTbl = table( ...
        string(targetCols(:)), maePerTarget(:), rmsePerTarget(:), mapePerTarget(:), ...
        'VariableNames', {'Target', 'Test_MAE', 'Test_RMSE', 'Test_MAPE_Pct'} ...
    );
    disp(metricsTbl);
    fprintf('[MATLAB] Ridge Train Time: %.4fs | Inference Latency: %.4f ms/sample\n', ...
        trainTimeS, inferLatencyMsPerSample);
    writetable(metricsTbl, fullfile(outputDir, 'matlab_benchmark_metrics.csv'));

    %% 6. Residual & Rolling Z-Score Drift / Anomaly Detection
    valResid = double(Y_val_all) - Y_val_pred;
    valMed = median(valResid, 1);
    valMad = median(abs(valResid - valMed), 1);
    valStd = std(valResid, 0, 1);
    residScale = max(max(1.4826 * valMad, valStd), 1e-3);

    normTestResid = abs(testErr - valMed) ./ residScale;
    residualScore = max(normTestResid, [], 2);
    anomFlag = residualScore > residZThresh;

    rollResidScore = zeros(size(residualScore));
    driftFlag = false(size(residualScore));
    for eIdx = 1:numel(engineIds)
        mask = (meta_test_eng == engineIds(eIdx));
        rEng = residualScore(mask);
        rollMean = movmean(rEng, [driftWin - 1, 0], 'Endpoints', 'shrink');
        exceedCnt = movsum(double(rEng > rollingZThresh), [driftWin - 1, 0], 'Endpoints', 'shrink');
        rollResidScore(mask) = rollMean;
        driftFlag(mask) = (exceedCnt >= driftMinCount) | (rollMean >= rollingZThresh * 0.85);
    end

    fprintf('[MATLAB] Test Anomalies: %d (%.2f%%) | Drift Steps: %d (%.2f%%)\n', ...
        sum(anomFlag), 100 * mean(anomFlag), sum(driftFlag), 100 * mean(driftFlag));

    anomTbl = table(meta_test_ts, meta_test_eng, residualScore, rollResidScore, anomFlag, driftFlag, ...
        'VariableNames', {'timestamp', 'engine_id', 'residual_score', 'rolling_residual_score', 'anomaly_flag', 'drift_flag'});
    writetable(anomTbl, fullfile(outputDir, 'matlab_anomaly_timeline.csv'));

    %% 7. Diagnostic Plot for First Engine
    firstMask = (meta_test_eng == engineIds(1));
    fig = figure('Visible', 'off', 'Position', [100, 100, 1100, 700]);
    subplot(2, 1, 1);
    plot(meta_test_ts(firstMask), Y_test_all(firstMask, 1), 'b-', 'LineWidth', 1.2); hold on;
    plot(meta_test_ts(firstMask), Y_test_pred(firstMask, 1), 'r--', 'LineWidth', 1.2);
    title(sprintf('MATLAB Forecast vs Actual: %s (%s)', targetCols{1}, engineIds(1)));
    legend({'Actual', 'Ridge Forecast'}, 'Location', 'northwest');
    grid on;

    subplot(2, 1, 2);
    plot(meta_test_ts(firstMask), residualScore(firstMask), 'Color', [0.1 0.45 0.75]); hold on;
    plot(meta_test_ts(firstMask), rollResidScore(firstMask), 'm-', 'LineWidth', 1.4);
    yline(residZThresh, 'r--', 'Anomaly Threshold');
    title('MATLAB Residual Score & Rolling Drift Indicator');
    legend({'Residual Z-Score', 'Rolling Drift Mean'}, 'Location', 'northwest');
    grid on;

    saveas(fig, fullfile(outputDir, 'matlab_diagnostics.png'));
    close(fig);
    fprintf('[MATLAB] Saved outputs to %s\n', outputDir);
end
