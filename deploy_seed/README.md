# deploy_seed

`embeddings.sqlite` in this folder is a cache of the embeddings of the three sample documents. The public demo on Streamlit Community Cloud
copies it to its (temporary) storage when it starts, so that indexing the documents does not have to run the embedding model again.

Create or refresh it on your own machine, with the real embedding model, after any change of the chunking or of the sample documents:

```bash
python -m scripts.build_demo_seed
```

Without the file the demo still works; it only starts more slowly. The file holds vectors of public texts, no secrets.
