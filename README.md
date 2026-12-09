# Gut Microbiome Pulmonary Disease State Classification

Supervised denoising autoencoder workflow for disease state classification of subjects from pulmonary disease studies, originating from the [Meta2DB database](https://academic.oup.com/bioinformatics/article/42/7/btag422/8723243) curated by the Lawrence Livermore National Laboratory.


## Makefile Targets Information

- `environment`: Create conda environment. Activate this environment with `conda activate gut-microbiome-pulmonary`.

- `update`: Update existing conda environment if needed.

- `remove-env`: Remove the conda environment. Deactivate the environment first before removing.

- `download`: Download Meta2DB files via Zenodo API. The downloaded data can be found in the `data/meta2db_data/` subfolder afterwards. If the Zenodo API is unavailable for whatever reason, you can also download the corresponding data on the [Zenodo](https://zenodo.org/records/17315984) or [Lawrence Livermore National Laboratory](https://gdo-meta2db.llnl.gov/downloads) database webpages.

- `extract`: Extract all the microbiome profile data from `data/meta2db_data/meta2db_microbiome profiles.zip`.

- `combine`: Combine all the Meta2DB studies' genus-level fecal microbiome data together, which will be saved into the file `data/meta2db_combined_fecal_abundances.parquet` unless otherwise specified.

- `run`: Perform disease state classification of Meta2DB pulmonary disease studies with the autoencoder model.

- `clean`: Remove `data/meta2db_data/` subdirectory from repository.


## Where to Start

1. Begin by creating your environment with `make environment`, and activate it with `conda activate gut-microbiome-pulmonary`.

2. Afterwards, you can optionally download the Meta2DB data with `make download`, extract microbiome files with `make extract`, then run `make combine` to create the `data/meta2db_combined_fecal_abundances.parquet` file if it does not already exist already in your `data/` subdirectory.

3. Otherwise, you can start with `make run` to perform the full denoising autoencoder classification workflow. Please note that tuning the hyperparameters across 50 trials will take a few minutes to run.

Output plots can be found in the `images/` subdirectory.


## Submodules

- `data/combine_meta2db_data.py`: Combines all the Meta2DB studies' genus-level data specific to the gut microbiome.
- `autoencoder_model.py`: Contains the implementation of the denoising autoencoder.
- `utils/preprocess_data.py`: Preprocesses the combined data (removing contaminants, filtering data to only pulmonary studies, batch correction, etc.)
- `utils/train_validate.py`: Train, validate, and evaluate autoencoder model.
- `utils/visualize_results.py`: Visualizing the results of the autoencoder classification workflow.
- `data/EDA.ipynb`: Exploratory data analysis of the pulmonary studies (sample counts, metadata, feature filtering), including observed genus richness by study and a richness-only logistic regression baseline.

## Expected Example Output

`make run` should give you the following final output in your terminal:
```
Best Hyperparameters: {'hidden_dim1': 58, 'latent_frac': 0.4763606692476, 'lr': 0.0009638074486004635, 'weight_decay': 0.054645655872248566, 'noise_std': 0.2280731752903036, 'recon_weight': 0.19838108628400308, 'DArate': 0.26850282168702644, 'num_epochs': 17}

Performing stratified k-fold cross validation with the final hyperparameters...

Fold 1 - Final train CE loss: 0.06028, Final validation CE loss: 0.38380, Validation accuracy: 0.85714, Validation AUC: 0.89824
Fold 2 - Final train CE loss: 0.10347, Final validation CE loss: 0.33348, Validation accuracy: 0.82857, Validation AUC: 0.93525
Fold 3 - Final train CE loss: 0.08690, Final validation CE loss: 0.50759, Validation accuracy: 0.77143, Validation AUC: 0.82765
Fold 4 - Final train CE loss: 0.08799, Final validation CE loss: 0.33690, Validation accuracy: 0.84058, Validation AUC: 0.91973
Fold 5 - Final train CE loss: 0.07399, Final validation CE loss: 0.27660, Validation accuracy: 0.89855, Validation AUC: 0.95337

Final validation accuracies for each fold:
 [0.8571428571428571, 0.8285714285714286, 0.7714285714285715, 0.8405797101449275, 0.8985507246376812]
Final validation AUCs for each fold:
 [0.8982423681776134, 0.9352451433857539, 0.8276515151515152, 0.9197292069632494, 0.9533730158730159]

Test accuracy: 0.896551724137931, Test AUC: 0.9430992736077481, Test F1 Score: 0.926829268292683

              precision    recall  f1-score   support

     healthy       0.91      0.75      0.82        28
    diseased       0.89      0.97      0.93        59

    accuracy                           0.90        87
   macro avg       0.90      0.86      0.88        87
weighted avg       0.90      0.90      0.89        87

Plots have been saved to the 'images/' subdirectory.
```
