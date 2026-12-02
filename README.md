
# JAPRI — AI-Powered Job Recommendation System

**Bangkit Academy 2023 | Machine Learning Capstone Project**

An Indonesian-language job recommendation system using BERT to help users discover relevant short-term and informal employment opportunities based on their personal descriptions, skills, and interests.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![BERT](https://img.shields.io/badge/Model-Indonesian%20BERT-blue)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-7F52FF?logo=kotlin&logoColor=white)

> This repository is a personal portfolio fork of the original JAPRI collaborative capstone project. It highlights my contributions to the machine learning workstream while preserving the original project ownership and team credits.

## Table of Contents

1. [Project Overview](#01-project-overview)
2. [My Role & Contributions](#02-my-role--contributions)
3. [System Architecture](#03-system-architecture)
4. [Machine Learning Implementation](#04-machine-learning-implementation)
5. [Challenges & Technical Decisions](#05-challenges--technical-decisions)
6. [Results & Application Preview](#06-results--application-preview)
7. [Source Code](#07-source-code)
8. [Learning & Reflection](#08-learning--reflection)
9. [Original Repository & Team Credits](#09-original-repository--team-credits)

---

## 01. Project Overview

### Background

Finding suitable short-term and informal employment opportunities can be challenging, particularly when job seekers are unfamiliar with job titles that match their skills and experience.

Traditional keyword-based job searches may struggle to understand the relationship between a person's description and the type of work they are qualified to perform.

### Proposed Solution

JAPRI (Jasa Per Hari) is an Android-based application designed to help users discover relevant informal employment opportunities through natural language processing.

Instead of requiring users to know specific job titles, the system allows them to describe their skills, experience, or preferred working conditions in Indonesian.

The machine learning model processes the description and recommends relevant job categories based on predicted probabilities.

### Project Objectives

- Improve accessibility to informal and short-term employment opportunities.
- Use natural language processing to understand Indonesian-language user descriptions.
- Provide multiple job recommendations rather than a single prediction.
- Integrate machine learning capabilities into a mobile application.

---

## 02. My Role & Contributions

**Role: Machine Learning Team Member**

As part of the Machine Learning team, I contributed to the development and experimentation of the NLP-based job recommendation component.

My work focused on the following areas:

| Area | Contribution |
|---|---|
| Data Preparation | Preparing Indonesian-language job descriptions and corresponding occupation labels |
| Text Preprocessing | Tokenizing textual inputs and encoding job categories |
| Model Development | Working with a pretrained Indonesian BERT model and a neural network classification head |
| Model Training | Training the model using TensorFlow and monitoring training and validation performance |
| Recommendation Logic | Developing probability-based job recommendation logic |
| Model Serving | Exploring Flask-based inference and deployment using ngrok |

The original machine learning experimentation notebook is available in the Source Code section below.

I collaborated with other Machine Learning members, Mobile Development developers, and Cloud Computing members to support the overall application.

---

## 03. System Architecture

The JAPRI system was designed around three main components: mobile development, backend services, and machine learning.

```mermaid
flowchart TD
    A[User] --> B[Android Application - Kotlin]
    B --> C[Backend Service]
    C --> D[Flask ML Service]
    D --> E[BERT Tokenizer]
    E --> F[Indonesian BERT]
    F --> G[Classification Head]
    G --> H[Softmax Probabilities]
    H --> I[Rank and Filter Job Categories]
    I --> D
    D --> C
    C --> B
```

### Machine Learning Workflow

```mermaid
flowchart LR
    A[Job Dataset] --> B[Text Tokenization]
    B --> C[Label Encoding]
    C --> D[Data Splitting]
    D --> E[BERT Training]
    E --> F[Validation]
    F --> G[Saved Model]
    G --> H[Flask Inference]
```

### Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| NLP Model | Indonesian BERT |
| Deep Learning | TensorFlow and Keras |
| NLP Library | Hugging Face Transformers |
| Data Processing | Pandas and NumPy |
| Preprocessing | Scikit-learn |
| Visualization | Matplotlib |
| Model Serving | Flask |
| Development Environment | Google Colab |
| Mobile Application | Kotlin |
| Deployment Experiment | ngrok |

---

## 04. Machine Learning Implementation

### 4.1 Dataset Preparation

The dataset contains Indonesian-language descriptions associated with different occupation categories.

The main dataset attributes are:

| Attribute | Description |
|---|---|
| ID | Record identifier |
| Nama Pekerjaan | Occupation name used as the target label |
| Bidang Pekerjaan | Employment sector |
| Deskripsi Diri | Textual description used as model input |

The machine learning task is formulated as a multiclass text classification problem.

The model receives a textual description and predicts the probability distribution across available occupation classes.

### 4.2 Text Preprocessing

The project uses a pretrained BERT tokenizer specifically developed for Indonesian text.

```python
tokenizer = BertTokenizer.from_pretrained(
    "cahya/bert-base-indonesian-522M"
)

tokenized_deskripsi = tokenizer(
    deskripsi_diri.tolist(),
    padding=True,
    truncation=True,
    return_tensors="tf"
)
```

The occupation names are converted into numerical labels using `LabelEncoder`.

```python
label_encoder = LabelEncoder()

encoded_labels = label_encoder.fit_transform(
    bidang_pekerjaan
)
```

The dataset is initially divided into an 80% training pool and a 20% held-out test set.

A further 10% of the training pool is reserved for validation during training.

### 4.3 Model Architecture

The model uses pretrained Indonesian BERT as its contextual text representation component.

The classification head takes the representation of the first token from BERT's last hidden state and passes it through fully connected layers.

```mermaid
flowchart TD
    A[Indonesian Text] --> B[BERT Tokenizer]
    B --> C[Pretrained Indonesian BERT]
    C --> D[First Token Representation]
    D --> E[Dropout 0.3]
    E --> F[Dense 256 - ReLU]
    F --> G[Dropout 0.2]
    G --> H[Dense 128 - ReLU]
    H --> I[Softmax Output]
    I --> J[Occupation Probabilities]
```

The classification head was implemented as follows:

```python
bert_model = TFBertModel.from_pretrained(
    "cahya/bert-base-indonesian-522M"
)

input_ids = tf.keras.Input(
    shape=(None,),
    dtype="int32"
)

bert_output = bert_model(input_ids)[0]

x = Dropout(0.3)(bert_output[:, 0, :])
x = Dense(256, activation="relu")(x)
x = Dropout(0.2)(x)
x = Dense(128, activation="relu")(x)

output = Dense(
    units=len(np.unique(encoded_labels)),
    activation="softmax"
)(x)

model = Model(
    inputs=input_ids,
    outputs=output
)
```

### 4.4 Model Training

The model was trained using the following configuration:

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.00001 |
| Epochs | 35 |
| Batch Size | 16 |
| Loss Function | Sparse Categorical Crossentropy |
| Evaluation Metric | Accuracy |
| Validation Split | 0.1 |

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    train_inputs,
    train_labels,
    epochs=35,
    batch_size=16,
    validation_split=0.1
)
```

A low learning rate was used when adapting the pretrained language model to the occupation classification task.

Dropout layers were included in the classification head to help reduce overfitting.

### 4.5 Job Recommendation Logic

Rather than returning only the occupation with the highest probability, the recommendation function ranks the predicted occupation classes.

Classes with probabilities equal to or greater than a specified threshold are returned as recommendations.

The original implementation uses a threshold of `0.15`.

```python
def predict_job_description(description, threshold=0.15):
    tokenized_input = tokenizer(
        description.lower(),
        padding=True,
        truncation=True,
        return_tensors="tf"
    )

    predictions = model.predict(
        tokenized_input.input_ids.numpy()
    )[0]

    ranked_indices = np.argsort(predictions)[::-1]

    recommendations = []

    for idx in ranked_indices:
        probability = predictions[idx]

        if probability < threshold:
            break

        job_name = label_encoder.inverse_transform([idx])[0]

        recommendations.append(
            (job_name, float(probability))
        )

    return recommendations
```

This simplified version illustrates the probability-ranking approach used in the original notebook.

Although the original notebook refers to these values as similarity scores, they are technically softmax class probabilities rather than cosine similarity scores.

### 4.6 Model Serving

After training, the model was saved in HDF5 format.

```python
model.save("model.h5")
```

Flask was used to experiment with serving the trained model through an HTTP endpoint.

Two inference approaches were explored:

- Returning the occupation with the highest predicted probability.
- Returning multiple occupations that satisfy the probability threshold.

Ngrok was used to expose the local development server during prototyping.

---

## 05. Challenges & Technical Decisions

### Challenge 1: Understanding Indonesian-Language Descriptions

Job seekers may describe similar skills using different vocabulary, sentence structures, and expressions.

A keyword-based approach may not capture these contextual relationships effectively.

**Technical approach:**

The project used a pretrained Indonesian BERT model to generate contextual representations of textual descriptions.

This allowed the model to learn relationships between descriptions and occupation categories.

### Challenge 2: Providing Multiple Relevant Recommendations

A user's skills may correspond to more than one occupation.

Returning only the most probable class can limit the diversity of recommendations.

**Technical approach:**

Instead of relying exclusively on `argmax`, the model's softmax output was sorted and filtered using a probability threshold.

This enabled the prototype to return multiple candidate occupations.

### Challenge 3: Model Generalization

The training results showed a difference between training and validation accuracy.

This raised the question of how reliably the model would handle descriptions that differ from the examples seen during training.

**Technical considerations:**

- Dropout regularization.
- Monitoring training and validation loss.
- Using a low learning rate for pretrained model adaptation.
- Evaluating the model on unseen descriptions.

The original notebook uses dropout and validation monitoring. More comprehensive generalization testing remains an area for further improvement.

### Challenge 4: Connecting the Model to an Application

A trained model is not directly usable by an Android application without an inference service.

**Technical approach:**

The model was saved and loaded into a Flask development server. This allowed the team to explore how textual inputs could be submitted and predictions returned through an HTTP endpoint.

---

## 06. Results & Application Preview

### Model Performance

The original training notebook recorded the following results at epoch 35:

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 99.81% | 94.22% |
| Loss | 0.0509 | 0.3300 |

These results demonstrate that the model learned the relationship between Indonesian-language descriptions and occupation categories during the original experiment.

The difference between training and validation accuracy also indicates that generalization should be investigated further.

These are training and validation results, not final test-set or production performance metrics.

### Training Curves

![Training and Validation Curves](assets/training-curves.png)

### Application Preview

![JAPRI Application](assets/japri-app.jpg)

The application prototype includes user profiles, employment categories, service discovery, and job recommendation features.

### Project Documentation & Design

- [Capstone Presentation — Canva](https://www.canva.com/design/DAF3qRh2tEA/yNq8ZofIXsDI0u3dPnSFNw/view)
- [Application UI/UX Design — Figma](https://www.figma.com/design/CTV4i4QZk1VokaxGn1aWkV/APLIKASI-JAPRI?node-id=0-1&p=f)
- [Project Documentation — Google Docs](https://docs.google.com/document/d/1Wp7YsAWyGb9MuJ8MArWGgOgl4ZWMgiP7xqkrhEWV9FQ/edit)

---

## 07. Source Code

### Machine Learning Notebook

The following notebook contains the original machine learning experimentation workflow, including data loading, preprocessing, model development, training, recommendation logic, and Flask deployment experiments.

- [Machine Learning Experimentation Notebook](notebooks/Project_Capstone_Japri_Final_Version.ipynb)

The notebook requires the original training dataset and compatible TensorFlow and Transformers dependencies to reproduce the experiment.

### Repository Branches

| Branch | Description |
|---|---|
| [main](../../tree/main) | Project documentation |
| [Machine-Learning](../../tree/Machine-Learning) | Original machine learning workstream |
| [backend-ml-api](../../tree/backend-ml-api) | Machine learning API workstream |
| [Android](../../tree/Android) | Mobile development workstream |
| [cc-dev](../../tree/cc-dev) | Cloud computing workstream |

### Repository Organization

```text
Capstone-Project-JAPRI/
│
├── README.md
├── assets/
│   ├── training-curves.png
│   └── japri-app.jpg
│
└── notebooks/
    └── Project_Capstone_Japri_Final_Version.ipynb
```

The directory structure above describes the additional documentation and notebook included in this personal portfolio fork.

The original team implementation remains organized in its respective Git branches.

---

## 08. Learning & Reflection

JAPRI was an important experience in my machine learning journey because it introduced me to the process of developing an NLP model as part of a collaborative application.

I learned that using a powerful pretrained model does not automatically guarantee useful recommendations. The way a problem is formulated, the quality of the training data, and the interpretation of model outputs are equally important.

The project also helped me understand the difference between developing a model in a notebook and preparing it for application integration.

Working alongside Mobile Development and Cloud Computing members gave me a broader perspective on how machine learning fits into a complete software system.

### Future Improvements

If I were to revisit JAPRI today, I would focus on:

- Explicit attention masks and consistent tokenization during training and inference.
- Stratified data splitting and independent test-set evaluation.
- Per-class precision, recall, and F1-score analysis.
- Recommendation-specific metrics such as Precision@K and Recall@K.
- Comparing classification-based recommendations with embedding-based semantic retrieval.
- Calibrating prediction probabilities and recommendation thresholds.
- Saving the tokenizer and label encoder alongside the trained model.
- Improving model-serving reliability and reproducibility.

These improvements would help bridge the gap between a successful machine learning prototype and a reliable real-world recommendation system.

---

## 09. Original Repository & Team Credits

### Bangkit Academy 2023

**Capstone Team: CH2-PS176**

JAPRI was developed collaboratively by seven members across three learning paths.

### Machine Learning

| Name | Institution |
|---|---|
| Gede Eka Purnama Putra | Institut Teknologi dan Bisnis STIKOM Bali |
| **Ahmad Raihan** | **Politeknik Negeri Sriwijaya** |
| Laila Himatul Khaizah | Universitas Diponegoro |

### Mobile Development

| Name | Institution |
|---|---|
| Haerunnisya Makmur | Universitas Negeri Makassar |
| Arisya Riani | Politeknik Negeri Padang |

### Cloud Computing

| Name | Institution |
|---|---|
| Khoerul Anam | Universitas Pasundan |
| Fauzan Salim | Universitas Muhammadiyah Riau |

### Original Repository

[eka-purnama/Capstone-Project-JAPRI](https://github.com/eka-purnama/Capstone-Project-JAPRI)

This portfolio fork documents my machine learning involvement while acknowledging the contributions and ownership of all original team members.

---

**Ahmad Raihan**

Machine Learning Team Member — Bangkit Academy 2023

[GitHub](https://github.com/ahmadraihan154) |
[LinkedIn](https://www.linkedin.com/in/ahmadraihansaputra)
