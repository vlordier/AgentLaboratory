# General-purpose imports
#
# NOTE: this module is star-imported by ai_lab_repo / mlesolver / papersolver
# (``from common_imports import *``), and generated code may rely on the names
# bound here (torch, np, pd, sklearn submodules, ...).  Every name that used
# to be bound here therefore stays bound.  Cheap / common imports (stdlib,
# numpy, pandas, ...) are imported unconditionally.  Heavy optional imports
# are each wrapped in ``try/except ImportError`` and fall back to ``None`` so
# that a missing or broken optional dependency degrades gracefully instead
# of crashing startup.

# Standard library (cheap, always available)
import os
import sys
import json
import time
import re
import math
import logging
import random
import shutil
import pathlib
import argparse
import itertools
import datetime
import collections
import subprocess
import csv
import sqlite3
import pickle
import gzip
import zipfile
import tarfile
import glob
import multiprocessing
from multiprocessing import Pool
import hashlib
import uuid
import base64
import warnings
from functools import partial, lru_cache

# Data manipulation and analysis (cheap / commonly available)
import pandas as pd
import numpy as np

try:
    import yaml
except ImportError:
    yaml = None

try:
    import h5py
except ImportError:
    h5py = None

# Visualization (optional)
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    import seaborn as sns
except ImportError:
    sns = None

try:
    import plotly.express as px
    import plotly.graph_objects as go
except ImportError:
    px = None
    go = None

# Hugging Face & Transformers (optional, heavy)
try:
    import transformers
except ImportError:
    transformers = None

# Deep learning frameworks (optional, heavy)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, random_split
except ImportError:
    torch = None
    nn = None
    optim = None
    F = None
    DataLoader = None
    Dataset = None
    random_split = None

# tensorflow / keras are intentionally not imported: they are heavy and
# were unpinned, which broke clean installs.  Keep the names bound (to
# None) so star-imports keep working.
tf = None
keras = None

# NLP Libraries (optional)
try:
    import tiktoken
except ImportError:
    tiktoken = None

try:
    import nltk
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer, WordNetLemmatizer
except ImportError:
    nltk = None
    word_tokenize = None
    sent_tokenize = None
    stopwords = None
    PorterStemmer = None
    WordNetLemmatizer = None

try:
    import spacy
except ImportError:
    spacy = None

try:
    import sacremoses
except ImportError:
    sacremoses = None

# Diffusers for image generation and stable diffusion (optional, heavy)
try:
    import diffusers
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
except ImportError:
    diffusers = None
    StableDiffusionPipeline = None
    DPMSolverMultistepScheduler = None

# Performance acceleration libraries (optional, heavy)
try:
    import accelerate
    from accelerate import Accelerator
except ImportError:
    accelerate = None
    Accelerator = None

# Hugging Face Hub utilities (optional)
try:
    import huggingface_hub
    from huggingface_hub import HfApi, notebook_login
except ImportError:
    huggingface_hub = None
    HfApi = None
    notebook_login = None

# Scikit-learn for machine learning (optional)
try:
    import sklearn
    from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.svm import SVC
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from sklearn.metrics.pairwise import linear_kernel, cosine_similarity
except ImportError:
    sklearn = None
    train_test_split = None
    GridSearchCV = None
    RandomizedSearchCV = None
    accuracy_score = None
    precision_score = None
    recall_score = None
    f1_score = None
    classification_report = None
    confusion_matrix = None
    StandardScaler = None
    MinMaxScaler = None
    LabelEncoder = None
    PCA = None
    KMeans = None
    SVC = None
    TfidfVectorizer = None
    CountVectorizer = None
    linear_kernel = None
    cosine_similarity = None

# Statistical analysis (optional)
try:
    import scipy
    from scipy import stats, signal, spatial
    from scipy.optimize import minimize
    from scipy.spatial.distance import euclidean, cosine
    from scipy.linalg import svd, eig
except ImportError:
    scipy = None
    stats = None
    signal = None
    spatial = None
    minimize = None
    euclidean = None
    cosine = None
    svd = None
    eig = None

try:
    from statsmodels.api import OLS, Logit
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller, pacf, acf
except ImportError:
    OLS = None
    Logit = None
    ARIMA = None
    adfuller = None
    pacf = None
    acf = None

# Image processing and handling (optional)
try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import imageio
except ImportError:
    imageio = None

try:
    from skimage import io, color, filters, transform, exposure
except ImportError:
    io = None
    color = None
    filters = None
    transform = None
    exposure = None

# Miscellaneous utilities
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# Other advanced libraries (optional)
try:
    import pydantic
except ImportError:
    pydantic = None

try:
    import requests
except ImportError:
    requests = None

try:
    import aiohttp
except ImportError:
    aiohttp = None
