## Background  

Survey response data is unstructured.

## Pipeline running 
#### Step 1. Preprocessing of survey data using SANDS-NCHS package 

- SANDS-NCHS: https://huggingface.co/NCHS/SANDS

- How to run the script: 

```
python step1_sands_filter.py \ 
    --xlsx /Users/vaishnavikapoor/Desktop/votavi_project/data/VOTAVI_qualitative_v0.1.xlsx \                 
    --kept-out sands_kept.csv \
    --excluded-out sands_excluded.csv
```

#### Step 2. Running Ollama for theme classification.

```
python step2_ollama_coding.py \                                                              
    --kept-csv sands_kept.csv \
    --concept-json /Users/vaishnavikapoor/Desktop/votavi_project/data/concept_dictionary_v2_10pos_5neg.json \
    --limit 20
```

## Results visualization notebook:

```
demo_notebooks/Ollama_plotting_results.ipynb
```