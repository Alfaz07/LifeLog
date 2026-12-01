LifeLog project files

Files:
- app.py: Streamlit user interface
- preprocessing.py: text cleaning and dataframe preparation
- search_engine.py: TF-IDF and Sentence Transformer search
- evaluation.py: Precision@K, Recall@K, Reciprocal Rank and MRR
- requirements.txt: required packages

Setup:
1. Put these files in one folder.
2. Copy lifelog_custom_notes_500.csv into the same folder.
3. Activate the Python environment that has your packages installed.
4. Install any missing packages:
   python -m pip install -r requirements.txt
5. Run:
   python -m streamlit run app.py

The first run downloads the all-MiniLM-L6-v2 model and may take some time.
Keep your original Jupyter notebook as your learning record.
