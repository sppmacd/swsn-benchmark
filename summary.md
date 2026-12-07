# Summary

Mean ± standard deviation over seeds 15 (test split, or cross-validation for GEval). Lower is better for rmse, mae and root_mean_squared_error.

Walk options: {'undirected': True, 'acyclic': True, 'degree_alpha': 1.0}

| dataset | task | metric | rdf2vec | geordf2vec |
| --- | --- | --- | --- | --- |
| geonames_PL | feature_class | accuracy | 0.8784 | 0.8760 |
| geonames_PL | feature_class | macro_f1 | 0.3396 | 0.3261 |
| geonames_PL | feature_class | mcc | 0.5533 | 0.5431 |
| geonames_PL | population | rmse | 0.6350 | 0.6281 |
| geonames_PL | population | mae | 0.4888 | 0.4849 |
| geonames_PL | population | r2 | 0.1078 | 0.1270 |
| dmg777k | class | accuracy | 0.4843 | 0.4908 |
| dmg777k | class | macro_f1 | 0.4182 | 0.4158 |
| dmg777k | class | mcc | 0.3154 | 0.3160 |
| dbpedia | classification_AAUP | accuracy (best model) | 0.6594 | 0.6485 |
| dbpedia | classification_Cities | accuracy (best model) | 0.7279 | 0.7817 |
| dbpedia | classification_Forbes | accuracy (best model) | 0.6113 | 0.6184 |
| dbpedia | classification_MetacriticAlbums | accuracy (best model) | 0.7408 | 0.7492 |
| dbpedia | classification_MetacriticMovies | accuracy (best model) | 0.7982 | 0.7916 |
| dbpedia | clustering_cities2000AndCountries_cluster | adjusted_rand_index (best model) | 0.8692 | 0.8916 |
| dbpedia | clustering_citiesAndCountries_cluster | adjusted_rand_index (best model) | 0.8869 | 0.8695 |
| dbpedia | clustering_citiesMoviesAlbumsCompaniesUni_cluster | adjusted_rand_index (best model) | 0.9208 | 0.9224 |
| dbpedia | clustering_teams_cluster | adjusted_rand_index (best model) | 0.0818 | 0.0083 |
| dbpedia | regression_AAUP | root_mean_squared_error (best model) | 72.0756 | 71.6602 |
| dbpedia | regression_Cities | root_mean_squared_error (best model) | 15.6469 | 15.8554 |
| dbpedia | regression_Forbes | root_mean_squared_error (best model) | 35.0411 | 35.8467 |
| dbpedia | regression_MetacriticAlbums | root_mean_squared_error (best model) | 12.6306 | 12.5849 |
| dbpedia | regression_MetacriticMovies | root_mean_squared_error (best model) | 18.1353 | 17.8952 |
