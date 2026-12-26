# -*- coding: utf-8 -*-
"""
Created on Tue Sep 22 20:43:42 2020

@author: 49009427
"""
import setuptools


with open('README.md', encoding='utf-8') as f:
    long_description = f.read()


setuptools.setup(
    name="GenHMM1d",
    version="0.1.0",
    author="Mamadou Yamar Thioub and Bouchra R Nasri",
    author_email="mamadou-yamar.thioub@hec.ca",
    description="Inference, goodness-of-fit tests, and predictions for continuous and discrete univariate Hidden Markov Models (HMM). The goodness-of-fit test is based on a Cramer-von Mises statistic and uses parametric bootstrap to estimate the p-value. The description of the methodology is taken from Nasri, Remillard and Thioub (2020) <doi: 10.1002/cjs.11534>.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/mamadouyamar/GenHMM1d",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    packages=['genhmm1d'],
    install_requires=['numpy', 'scipy', 'pandas', 'matplotlib', 'joblib', 'statsmodels'],
    python_requires='>=3.6',
)
