# RFM Customer Segmentation

Build recency, frequency and monetary features and compare K-means clusters using silhouette scores.

AI-assisted portfolio case study using deterministic synthetic data. No client or employer records.

## Reproduce

```bash
pip install -r requirements.txt
python run.py
python -m unittest discover -s tests -v
```

## Preview

![Analysis chart](outputs/segments.png)

## Results

See [report](outputs/segments.html), [metrics](outputs/metrics.json), and the CSV outputs. The HTML is the packaged report snapshot; the Python script regenerates analytical outputs.

Cluster labels are arbitrary; validate business implications before applying them to actual customers.

Originally developed in the [analytics portfolio lab](https://github.com/HimanshuKumar2k4/portfolio/tree/main/analytics-lab).

## Validation

1 project-specific automated test passed locally.
