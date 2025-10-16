# Deep Bayesian Inference for Vector-Borne Disease Models

This repository contains the code base for my Master's thesis *"[Deep Bayesian Inference for Vector-Borne Disease Models](thesis.pdf)"*. The project investigates the use of amortized Bayesian inference to estimate parameters in vector-borne disease models (SEIR-SEI) and aims to explore the limits of parameter recovery and uncertainty quantification with synthetic epidemic data.

---

## 🔍 Key Features

- **SEIR-SEI model for vector-borne diseases**
- Synthetic data generation for epidemic simulations  
- **Amortized Bayesian inference** using the **BayesFlow** framework
- **Learned summary statistics** through a combination of **Transformers & LSTM** for time-series data
- **Conditional invertible neural network (cINN)** to implement a **Normalizing flow**
- Evaluation via **Simulation-Based Calibration (SBC)** and **parameter recovery**  
- Analysis of **parameter identifiability** under varying data availability scenarios

---

## 🧾 Abstract

<p align="justify">
With vector-borne diseases predicted to spread and impact new regions worldwide due to climate change, understanding and modelling these systems is critical for implementing effective countermeasures. However, mathematical modelling and parameter inference for vector-borne diseases are challenging, especially since the limited data available often leads to practical parameter unidentifiability.
To address this issue, point estimates alone are insufficient, only full posterior distributions provide the necessary insights. We explore the use of simulation-based inference (SBI), a methodology that enables Bayesian parameter estimation when traditional methods are infeasible. SBI approximates the likelihood function through simulations instead of relying on analytical solutions, allowing us to work with complex models that are otherwise intractable. Advances in machine learning techniques have made amortized Bayesian inference, a form of SBI that allows for efficient inference across multiple datasets, a viable option.
This approach leverages modern neural networks to learn a mapping from data to posterior distributions. Although training these models is computationally expensive, once trained, inference is cheap, enabling efficient parameter estimation across diverse settings. 
In this study, we utilize the BayesFlow framework to investigate the potential of these methods and highlight the problem of practical unidentifiability for various scenarios. Our results demonstrate that incorporating data related to the mosquito population, alongside reported human case data, enables our models to accurately recover certain parameter subsets.
Despite these promising results, several challenges remain, including the need for problem-specific fine-tuning of the neural networks to achieve reliable posterior estimates, and the necessity of testing on more complex models for real-world applications.
Nonetheless, our findings indicate that, by addressing these remaining challenges, amortized Bayesian inference can play a significant role in the study of vector-borne diseases. This approach holds promise for enhancing our understanding of disease dynamics and contributing to more effective surveillance and control strategies.
</p>

---

## 💻 Requirements

This project was developed and tested with the following software versions:

| Package | Version |
|----------|----------|
| Python | 3.10.12 |
| Jupyter | 1.1.1 |
| BayesFlow | 1.1.6 |
| TensorFlow | 2.11.1 |
| TensorFlow Probability | 0.19.0 |
| SciPy | 1.14.0 |
| NumPy | 1.25.0 |
| pandas | 2.2.3 |
| Matplotlib | 3.9.1 |
| seaborn | 0.12.2 |
