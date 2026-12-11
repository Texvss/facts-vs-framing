# Run
```bash
cd code
python3 train.py -c configs/analyze.json
```

Results: `outputs/combined_analysis/metrics.json` inside `code/`.

Tests, from `code/`: `python3 -m unittest discover -s tests`.

For new model inference, open [NLP_Project.ipynb](NLP_Project.ipynb) in Google Colab,
select a T4 GPU and run all cells.
