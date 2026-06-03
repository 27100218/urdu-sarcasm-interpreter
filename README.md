# Cross-Generational Sarcasm Interpreter for Urdu

An end to end NLP system that does two things for Urdu text: it **detects** whether a statement is sarcastic, and then **explains** why in plain Urdu. The motivation was bridging cross generational communication gaps online, where the same message reads very differently depending on the reader. As far as we know, this is the first end to end sarcasm interpretation system (detection and explanation together) for Urdu.

> Graduate level NLP research project · Fall 2025

## What it does

Most sarcasm work stops at a yes or no label. This project goes a step further and generates a short, structured explanation of the sarcasm, so a reader who missed the tone can understand it. It runs as a live web app, so non technical users can paste in a tweet and get both the verdict and the reasoning.

## Highlights

- **84.29% detection accuracy** by fine tuning **XLM-RoBERTa** for binary sarcasm classification on roughly **20,000 Urdu tweets**, with balanced precision and recall.
- Parameter efficient fine tuning of **XGLM-1.7B** using **LoRA**, training only **0.14%** of the parameters, combined with 4-bit NF4 quantization so the whole thing fits and trains on a single consumer GPU.
- Built a **synthetic dataset of structured three part Urdu explanations** using GPT-4o-mini behind a strict validation pipeline that checks semantic coherence and structure, reaching **76% semantic similarity** to reference explanations on generative evaluation.
- **Deployed to production** on HuggingFace with an interactive Streamlit app for real time use.

## How the pieces fit together

The detection model (XLM-RoBERTa) decides if a message is sarcastic. The generation model (XGLM-1.7B with LoRA) produces the Urdu explanation. The explanation training data was generated and validated with a separate LLM pipeline, and everything is wrapped in a Streamlit front end for the demo.

## Tech stack

Python · PyTorch · HuggingFace Transformers · XLM-RoBERTa · XGLM-1.7B · LoRA and PEFT · bitsandbytes (4-bit NF4) · Streamlit

## Repository contents

| File | Description |