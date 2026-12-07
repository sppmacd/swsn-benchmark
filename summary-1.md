# Summary

Mean ± standard deviation over seeds 15 (test split, or cross-validation for GEval). Lower is better for rmse, mae and root_mean_squared_error.

Walk options: {'undirected': True, 'acyclic': True, 'degree_alpha': 1.0}

| dataset | task | metric | se-kge | haml |
| --- | --- | --- | --- | --- |
| geonames_PL | feature_class | accuracy | 0.8921 | 0.9112 |
| geonames_PL | feature_class | macro_f1 | 0.3628 | 0.3888 |
| geonames_PL | feature_class | mcc | 0.6160 | 0.6967 |
| geonames_PL | population | rmse | 0.6643 | 0.5983 |
| geonames_PL | population | mae | 0.5108 | 0.4623 |
| geonames_PL | population | r2 | 0.0234 | 0.2080 |
| dmg777k | class | accuracy | 0.5497 | 0.5227 |
| dmg777k | class | macro_f1 | 0.4378 | 0.4539 |
| dmg777k | class | mcc | 0.3615 | 0.3952 |
| dbpedia | classification_AAUP | accuracy (best model) | 0.5473 | 0.6148 |
| dbpedia | classification_Cities | accuracy (best model) | 0.6269 | 0.6317 |
| dbpedia | classification_Forbes | accuracy (best model) | 0.5613 | 0.6177 |
| dbpedia | classification_MetacriticAlbums | accuracy (best model) | 0.6529 | 0.6154 |
| dbpedia | classification_MetacriticMovies | accuracy (best model) | 0.7540 | 0.7132 |
| dbpedia | clustering_cities2000AndCountries_cluster | adjusted_rand_index (best model) | 0.5177 | 0.9171 |
| dbpedia | clustering_citiesAndCountries_cluster | adjusted_rand_index (best model) | 0.5762 | 0.8360 |
| dbpedia | clustering_citiesMoviesAlbumsCompaniesUni_cluster | adjusted_rand_index (best model) | 0.4622 | 0.9018 |
| dbpedia | clustering_teams_cluster | adjusted_rand_index (best model) | 0.0150 | -0.0015 |
| dbpedia | regression_AAUP | root_mean_squared_error (best model) | 87.9952 | 70.5549 |
| dbpedia | regression_Cities | root_mean_squared_error (best model) | 21.3865 | 18.2216 |
| dbpedia | regression_Forbes | root_mean_squared_error (best model) | 36.9881 | 36.7757 |
| dbpedia | regression_MetacriticAlbums | root_mean_squared_error (best model) | 13.1208 | 15.3441 |
| dbpedia | regression_MetacriticMovies | root_mean_squared_error (best model) | 19.1170 | 19.6256 |
