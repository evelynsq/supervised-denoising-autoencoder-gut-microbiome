environment:
	conda env create -f environment.yml

update:
	conda env update -n gut-microbiome-pulmonary -f environment.yml --prune

remove-env:
	conda remove --name gut-microbiome-pulmonary --all -y

# download Meta2DB files via Zenodo API
download:
	zenodo_get 17315984 -o ./data/meta2db_data

# extract all the microbiome profile data from .zip
extract: data/meta2db_data/meta2db_microbiome\ profiles.zip
	unzip "data/meta2db_data/meta2db_microbiome profiles.zip" -d data/meta2db_data

# combine all the Meta2DB studies' genus-level fecal microbiome data together
combine: data/combine_meta2db_data.py
	python data/combine_meta2db_data.py

# perform disease state classification of Meta2DB pulmonary disease studies with model
run: main.py autoencoder_model.py utils/preprocess_data.py utils/train_validate.py utils/visualize_results.py
	python main.py

clean:
	-chmod -R u+w data/meta2db_data
	rm -rf ./data/meta2db_data

