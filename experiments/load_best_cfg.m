function cfg = load_best_cfg(logDir)
%LOAD_BEST_CFG Read the per-model settings chosen by run_model_search into a cfg struct.
    cfg.k = read_best(logDir, 'knn');
    g = read_best(logDir, 'gbt');  cfg.gbtDepth = g(1);  cfg.gbtTrees = g(2);  cfg.gbtLr = g(3);
    r = read_best(logDir, 'rff');  cfg.rffGamma = r(1);  cfg.rffLambda = r(2);  cfg.rffDim = 1500;
    m = read_best(logDir, 'mlp');  cfg.mlpHidden = m(1);  cfg.mlpWd = m(2);
    cfg.mlpEpochs = 60;  cfg.mlpSeeds = 3;
end
