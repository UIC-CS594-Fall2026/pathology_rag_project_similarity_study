# CS 594: Vector Databases — Programming Project

**University of Illinois Chicago | Fall 2026**

**Instructor:** A. Asudeh

**Course website:** https://asudeh.github.io/teaching/archive/cs594fall26

## Project: VectorDB + RAG for Pathology

Pathology images contain rich visual information but often have limited descriptive metadata.

The goal of this programming project is to investigate whether existing image descriptions, combined with vector similarity search and retrieval-augmented generation (RAG), can provide useful descriptive information about pathology images.

In this project, I implement a RAG system. Given an input image, the system generates a summary which is compared against the ground truth summary using cosie distance after embedding using PLIP to determine its effectiveness.=

 (by embedding both the generated summary and the summary from the ground truth)

### Video Link: https://uofi.box.com/s/ob44m46mxq2ml9onqawto3th3y2ldgjj

## Suggested Resources

**Dataset: PathVQA**

- 4,998 pathology images
- 32,799 question-answer pairs
- Derived from pathology textbooks and the Pathology Education Informational Resource (PEIR)

Dataset: https://huggingface.co/datasets/flaviagiammarino/path-vqa

**Embedding model: PLIP**

Pathology Language-Image Pretraining (PLIP) is a candidate model for generating pathology image embeddings.

Repository: https://github.com/pathologyfoundation/plip

These resources are recommended starting points. The implementation design and evaluation methodology should be documented by each team.

## Team members and responsibilities

This project has only team member:

Vinayak Jha (vinayakj@uic.edu)

## System architecture and design choices

This project implements a RAG pipeline that provides summarized description of an input image from the pathology domain. Here, the description of the input image is hidden. To do so, we use the PathVQA dataset which consists of images, and corresponding question-answer pairs. We build the vector database and we store the images by using the PLIP encoder. In order to embed the question-answer pairs for a given image, we call an LLM (DeepSeek) to summarize the question-answer pairs for a given image. Then, we encode the summary using the PLIP encoder and store the text in a separate vector database (different from the image database).

For a given image, we summarize the question-answer pairs instead of embedding each question-answer separately because there can be important intra-image context shared across the pairs which would be lost without summarization. We also store this summary per image, i.e., each image has one summary which is also stored in the vector database.

Further, one of the PLIP's strengths is that it encodes the images and texts into the same vector space. Hence, for a given image, we can find the related summaries (texts) of images that are similar. We augment this by also obtaining related images, and subsequently retrieving their summaries.

We use DuckDB as the database since it has built-in support for parquet files, along with highly efficient processing of analytical queries that the project requires. DuckDB supports storing vectors, i.e., traditional relational tables with vectors as list of float values. Finally, in DuckDB we use the HNSW index.

Before discussing the system architecture, we first go over the preprocessing steps needed, given that we have motivated using DuckDB. The data was originally in the parquet file. We first load the data in DuckDB. The original question answer pairs was split into three categories: train, validation and test. For the current purposes, train and validation were combined into one table.


The DuckDB data model used for training and testing is shown in ![datamodel](image.png). The raw_data table is the original raw data from the parquet files. The tables on the left side of the table (and image_split) are created and insert into during the training phase. The tables on the right side are created and inserted into during the testing phase/

Below are the preprocessing and one-time steps performed on the training samples.

### Deduplicating based on the images
The original data contains question answer pairs and images in the same table. This leads to the table containing the same image multiple times. Along with increasing the storage size unnecessarily, it also increases the compute cost since the image column needs to be always deduplicated.

Hence, we perform deduplication and split the original data into two tables: image_split and qa_split. The former stores the image with a unique key (currently, integer), and the latter stores the question and answer pairs for an image (identified by the unique key). Effectively, qa_split has a foreign key to the image_split as shown in this diagram.

### Summarizing question answer pairs using LLM
The PLIP encoding model encodes the image and text into the same dimensional space, allowing them to be compared against and queried against each other. Based on the examples, the text needs to be a sentence rather than question and answer pairs (or a concatenation of question and answer pairs such as "Question: {question text}\nAnswer: {answer text}"). Hence, for each image, we ask an LLM (DeepSeek) to summarize the concatenation of question and answer pairs into an single sentence. The prompt utilized is shown below:
```
You are a simple summarizer. You are passed a list of question and answer pairs which you should summarize into one sentence, removing any redundancy between the questions and their answers. DO NOT USE RELY ON PAST KNOWLEDGE. USE INFORMATION THAT IS PRESENT IN THE QUESTION AND ANSWER PAIRS YOU MIGHT BE GIVEN MULTIPLE SUCH QUESTION AND ANSWER PAIRS AND YOU HAVE TO ALSO REMOVE REDUNDANT INFORMATION ACROSS QUESTIONS TOO. LIMIT YOUR OUTPUT TO 75 TOKENS. DO NOT ADD PHRASES LIKE "IMAGE SHOWS" OR ANY SUCH VARIATION
```
Further, in addition to the above prompt, we provide LLM the Question and Answer pairs for a given image. Example:
```
QUESTION: is heart present?
ANSWER: no

QUESTION: is endocrine present?
ANSWER: yes

QUESTION: does capillary show hashimoto 's thyroiditis?
ANSWER: no

QUESTION: where is this part in the figure?
ANSWER: endocrine system

QUESTION: what does this image show?
ANSWER: hashimoto 's thyroiditis

QUESTION: what is present?
ANSWER: endocrine

QUESTION: does this image show hashimoto 's thyroiditis?
ANSWER: yes
```

For a given image, we store the LLM summary of the question and answer pairs in the "qa_summary" table.

### Generating encodings
We generate the encodings of summary (from the "qa_summary" table, generated in the previous step) and the images (from the "image_split" table). The embeddings are stored in "summary_embed" and "image_embed" for the summary and images respectively.

Below are how the online processing is handled for a given input image. The goal is to generate descriptions of the image guided by the existing summary embeddings and the existing image embeddings.

### The RAG component
The RAG component is composed of multiple smaller components. As mentioned before, the goal is to obtain the description of an input image. Below are the various steps that are performed in this process. For all the vector comparisons, we use the cosine similarity.

1. Embed the input image to obtain the embedding.
2. Use the embedding to find the nearest top-5 neighbors in the summary_embed table (i.e., obtain the summaries that have embedding close to the input embedding). Since the embedding space of PLIP jointly stores images and texts, this is valid.
3. Use the embedding to find the nearest top-5 neighbors in the image_embed table (i.e., obtain the images that have the embedding close to the input embedding). For each of the image, we obtain the corresponding summary (through joins). Hence, after this step, we have LLM summaries for the images that are closest to the input image.
4. Now, we have the summaries from the summary similarity, and also from the image similarity. We give all these summaries to the LLM which further summarizes them to generate of the input image.

### High-level diagram
Below is the high-level diagram. The red is the input image. We have two vector databases. From the first (text) one, we obtain nearby summaries. From the second (image), we obtain nearby images, which we then look up again in the image-summary mapping to obtain the final summary. Summaries from the text and image search are fed into the LLM which then generates the comprehensive summary (shown in golden-yellow box) 
![alt text](image-9.png)
## Installation instructions and dependencies

The project depends on external Python modules. The tested Python version is 3.12.3, and the Python modules are listed below, which can also be found in `requirements.txt`:
```
langchain-openai
python-dotenv
duckdb==1.4.4
datasets
torch
torchvision
torchaudio
transformers[torch]
matplotlib
```

The installation instructions can be found in `setup.sh` (which can be run to perform the installation of all the dependencies along with PLIP model):
```bash
set -e
set -x
python3 -m venv .venv # Make a virtual environment
source .venv/bin/activate # Activate virtual environment
pip3 install -e requirements.txt # Install dependencies
cd plip_model/plip && pip3 install . # Install PLIP model
```

The plip_model contains the code for [PLIP embedding model from GitHub](https://github.com/PathologyFoundation/plip.git), reorganized to work with the newer pip3 version. 

## Instructions for running the system

To run the system, we first need to preprocess the training and the testing data (i.e., deduplicating based on images, summarizing question and answer pairs using LLM, generate embedding based on image and the summary, etc)

### 0. Preconditions
The instructions below assume that `setup.sh` was successfully executed. Further, they assume that there is a `.env` file that contains the `DEEPSEEK_API_KEY`. Example content of .env is:
```
DEEPSEEK_API_KEY=<secret key>
```

### I. Preprocessing

The preprocessing is done entirely by one file `preprocess_data.py`, and it provides several options to perform incremental preprocessing, allowing it to be restarted at the last successful step. Before we run that file, first, the data (i.e., the parquet files) need to be downloaded into a directory. In the below example, the data is downloaded into `./data/` directory.

Further, as mentioned before, we classify all the `train*` and `validation*` parquet files as "training dataset" and all the `test*` as the "testing dataset". To do so in a robust and extensible way, `./dataset.json` defines how the files are classified. Specifically, the contents of `./dataset.json` are as below, and they simply define the spec of which files are classified as testing or training datasets. Note that the `preprocess_data.py` assumes that the below parquet files are present in a data directory, which is configurable during run time. 
```json
{
    "test": [
        "test-00000-of-00003-e9adadb4799f44d3.parquet",
        "test-00001-of-00003-7ea98873fc919813.parquet",
        "test-00002-of-00003-1628308435019820.parquet"
    ],
    "train": [
        "train-00000-of-00007-f2d0e9ef9f022d38.parquet",
        "train-00001-of-00007-47d8e0220bf6c933.parquet",
        "train-00002-of-00007-7fb5037c4c5da7be.parquet",
        "train-00003-of-00007-74b9b7b81cc55f90.parquet",
        "train-00004-of-00007-77eea90af4a55dce.parquet",
        "train-00005-of-00007-5332ec423be520bd.parquet",
        "train-00006-of-00007-637a58c700b604af.parquet",
        "validation-00000-of-00003-90a5518d26493b67.parquet",
        "validation-00001-of-00003-cbfe947a3418595c.parquet",
        "validation-00002-of-00003-9ec816895bd3bc20.parquet"
    ]
}
```


Here is the usage documentation of the preprocess_data file:
```
usage: preprocess_data.py [-h] [--data_dir DATA_DIR] [--create_data | --no-create_data] [--check_distinct | --no-check_distinct] [--create_order | --no-create_order] [--split_table | --no-split_table]
                          [--llm_summary | --no-llm_summary] [--add_embed | --no-add_embed] [--add_image_embed | --no-add_image_embed] [--mode {all,train,test}]

options:
  -h, --help            show this help message and exit
  --data_dir DATA_DIR
  --create_data, --no-create_data
  --check_distinct, --no-check_distinct
  --create_order, --no-create_order
  --split_table, --no-split_table
  --llm_summary, --no-llm_summary
  --add_embed, --no-add_embed
  --add_image_embed, --no-add_image_embed
  --mode {all,train,test}
```

Before we dive deep into the various options, the execution that runs the preprocessing in its entirely is:
```bash
source .env && python3 preprocess_data.py --data_dir ./data/ --create_data --check_distinct --create_order --split_table --llm_summary --add_embed --add_image_embed --mode all
```

_Options_:

1. `--data_dir`: This points to the data directory where the parquet files are present.
2. `--create_data`: This option creates copies the parquet file data to DuckDB tables. No transformation is applied. Note that unless the `--mode` is not `all`, the script will create one DuckDB database for train (`train.db`) and for test (`test.db`). This creates the `raw_data` table.
3. `--check_distinct`: This option still checks if performing DuckDB `hash()` operation on the bytes of the image generates a unique hash, since there can be hash collisions. If hash is distinct, then we use hash as the group-by key (rather than using the image bytes as the key). 
4. `--create_order --split_table`: These two options use window functions over the `raw_data` table to allocate each occurrence of the image a unique id (specifically, the dense rank). Using these unique id, the `raw_data` is split into `qa_split` and `image_split`.
5. `--llm_summary`: The `qa_split` contains the multiple question answer pairs for each image, and an image can have multiple rows, corresponding to question answer pairs. This option triggers creation of `qa_summary`, which stores DeepSeek generated summary of question answer pairs for a given image. As an example, consider below question answer pairs for an image (from the `qa_split` table):
```
D from qa_split where dr=5;
┌─────────────────────────────────────────────────────────────────────────────────────────┬────────────────────────────────────────────────┬───────┐
│                                        question                                         │                     answer                     │  id   │
│                                         varchar                                         │                    varchar                     │ int64 │
├─────────────────────────────────────────────────────────────────────────────────────────┼────────────────────────────────────────────────┼───────┤
│ is hyperplasia present?                                                                 │ yes                                            │     5 │
│ what is present?                                                                        │ prostate                                       │     5 │
│ is prostate present?                                                                    │ yes                                            │     5 │
│ does cystadenocarcinoma malignancy show good example of nodule protruding into bladder? │ no                                             │     5 │
│ is heart present?                                                                       │ no                                             │     5 │
│ what does this image show?                                                              │ good example of nodule protruding into bladder │     5 │
│ does this image show good example of nodule protruding into bladder?                    │ yes                                            │     5 │
│ is nodule present?                                                                      │ no                                             │     5 │
│ what is present?                                                                        │ hyperplasia                                    │     5 │
└─────────────────────────────────────────────────────────────────────────────────────────┴────────────────────────────────────────────────┴───────┘
```
For the same image, DeepSeek generates the following summary (stored in `qa_summary`):
```
D from qa_summary where dr=5;
┌───────┬─────────┬────────────────────────────────────────────────────────────────────────────┐
│  dr   │ version │                                llm_summary                                 │
│ int32 │  int32  │                                  varchar                                   │
├───────┼─────────┼────────────────────────────────────────────────────────────────────────────┤
│   5   │    0    │ Prostate hyperplasia and nodule protruding into bladder present; no heart. │
└───────┴─────────┴────────────────────────────────────────────────────────────────────────────┘
```
Note that there some extra columns (version), which are for bookmarking purposes, not relevant for discussion.

6. `--add_embed`: This option simply takes the summaries for each image from `qa_summary` and generates and stores their embedding (generated from PLIP). The summary embeddings, for each image, are stored in `summary_embed`.

7. `--add_image_embed`: This option is similar to `--add_embed`. It generates and stores the embedding of each image (the actual image content) generated from PLIP. The image embeddings are stored in `image_embed`.

8. `--mode`: This option simply selects if training data should be currently processed or testing data or both (by passing it `all`)


After preprocessing both the training and testing datasets, we use the notebook to generate descriptions of images. In this notebook, users can select an image without any description and system will generate descriptions using vector-similarity search on both text and image, followed by LLM summarization.


### 2. RAG Notebook

The notebook can be run through jupyter or VSCode extension. In this documentation, VSCode is used. The notebook to run is `rag.ipynb`.

Then, run the first two cells of the notebook. The third cell has the following contents:

```python
IMAGE_ID = 3
perform_rag_on_image(cursor, IMAGE_ID)
```

Here are the operations that are performed by `perform_rag_on_image`. At this point, we have connection to both the train and test database (in DuckDB). Further, recall that the train database has summary_embed and image_embed.

1. From the *test* database, we obtain the image by it's IMAGE_ID (in this case, id=3). We call this image the input image, and also retrieve the embedding of the input image.
Here is the input image: </br>
![alt text](image-6.png)
2. In the *train* database, using the **summary_embed** and **qa_summary** table, we find the plain-text summaries that have encoding closest to the embedding of the input image. Specifically, we select up to 5 summaries with least cosine distance.
For example, for the above image, we get the following summaries (we also include the unique image ID that each summary represents) 
```
##################################################
Matched Summaries: 
Image ID: 342. Summary: Embryo-fetus and pharyngeal pouch remnant in 32yo man.
Image ID: 884. Summary: Metastatic carcinoma in lymph nodes; no endocervical polyp.
Image ID: 2043. Summary: Lymph nodes; nodular sclerosing Hodgkins disease present.
Image ID: 2926. Summary: Metastatic carcinoma in a lymph node from a stomach primary.
Image ID: 3330. Summary: Metastatic carcinoma in lymph node; 1-cm prepyloric polyp, leukemia.
```
3. In the **train** database, using the **image_embed**, we find the images that have encoding closest to the embedding of the input image. For example, for the above image, we get the following images:
Matched images: </br>
Image ID: 583. Distance: 0.09174895286560059 </br>
![alt text](image-1.png)  </br>
Image ID: 2861. Distance: 0.1452120542526245  </br>
![alt text](image-2.png)  </br>
Image ID: 3176. Distance: 0.1476084589958191  </br>
![alt text](image-3.png)  </br>
Image ID: 2992. Distance: 0.1491333246231079  </br>
![alt text](image-4.png)  </br>
Image ID: 2849. Distance: 0.15201938152313232  </br>
![alt text](image-5.png)  </br>

<!-- </details> -->
4. From the **train** database, we retrieve the LLM summaries of the above 5 images from the **qa_summary** table (recall that these summaries were generated during preprocessing)
5. Now, there are a total of 10 summaries (5 summaries from image-to-summary search), and (5 summaries to image-to-image search followed by database lookup of the summaries of the semantically similar images). First, perform a deduplication on these 10 summaries, Then, ask an LLM to generate a new summary combining these deduplicated summaries. We use DeepSeek again for this task. The below shows the 10 summaries retrieved, followed by the LLM generated generated summary by combining these summaries:
```
Summaries Retrieved: 
Metastatic carcinoma in a lymph node from a stomach primary.
Metastatic carcinoma in lymph nodes; no endocervical polyp.
Endocrine present; Hashimoto's thyroiditis shown; no lymphangiomatosis.
Embryo-fetus and pharyngeal pouch remnant in 32yo man.
Pancreatic fat necrosis, not single metastatic lesion.
Pancreatic fat necrosis, not adrenal lesion, in premature infant.
Pancreatic fat necrosis in the pancreas, without nuclear change.
Metastatic carcinoma in lymph node; 1-cm prepyloric polyp, leukemia.
Lymph nodes; nodular sclerosing Hodgkins disease present.
Normal pancreas is shown; infarction from shock is not.

###############################################

Rag Summary: 
Metastatic carcinoma in lymph nodes (stomach primary, prepyloric polyp, leukemia), nodular sclerosing Hodgkin's disease, pancreatic fat necrosis (not metastatic, adrenal, or single lesion; no nuclear change), normal pancreas without shock infarction, Hashimoto's thyroiditis with endocrine tissue and no lymphangiomatosis, embryo-fetus and pharyngeal pouch remnant in a 32-year-old man, and no endocervical polyp.
```

## Evaluation methodology and experimental results

To evaluate the system, we perform an ablation study to investigate if quality of summaries generated in the last step changes if we only use summaries from the text and or from the image search. In other words, consider the above example again. Recall that a total of 10 summaries was given to LLM. 5 of those were obtained by searching the image vector encoding against the previously-generated summaries in the **train** database (which we call image-vs-text). 

The remaining 5 summaries were obtained by searching the input image vector against the image vectors in the **train** database and then performing lookup to retrieve summaries of the closest images (which we call image-vs-image) 

```
[Summaries retrieved from image-vs-text search]
Embryo-fetus and pharyngeal pouch remnant in 32yo man.
Metastatic carcinoma in lymph nodes; no endocervical polyp.
Lymph nodes; nodular sclerosing Hodgkins disease present.
Metastatic carcinoma in a lymph node from a stomach primary.
Metastatic carcinoma in lymph node; 1-cm prepyloric polyp, leukemia.

[Summaries retrieved from image-vs-image search]
Endocrine present; Hashimoto's thyroiditis shown; no lymphangiomatosis.
Pancreatic fat necrosis, not single metastatic lesion.
Pancreatic fat necrosis, not adrenal lesion, in premature infant.
Pancreatic fat necrosis in the pancreas, without nuclear change.
Normal pancreas is shown; infarction from shock is not.
```

The summary generated was 
```
Rag Summary: 
Metastatic carcinoma in lymph nodes (stomach primary, prepyloric polyp, leukemia), nodular sclerosing Hodgkin's disease, pancreatic fat necrosis (not metastatic, adrenal, or single lesion; no nuclear change), normal pancreas without shock infarction, Hashimoto's thyroiditis with endocrine tissue and no lymphangiomatosis, embryo-fetus and pharyngeal pouch remnant in a 32-year-old man, and no endocervical polyp.
```

Recall that, during preprocessing, we also generate the summary for this image using the question-answer pairs (hidden from the above task). Hence, an interesting evaluation scenario is calculating the cosine distance between the summary generated via the vector-search powered RAG and the ground-truth summary, which is the summary generated from the ground truth (question and answer pairs).

Since the cosine distance can be challenging to interpret by itself, we study two other variations. Specifically, instead of using [Summaries retrieved from image-vs-text search] **and** [Summaries retrieved from image-vs-image search], we also generate summaries by using *just* image-vs-text and *just* image-vs-image.

The `generate_test.py` generates three tables: 
1. `rag_summary`: This stores the RAG generated summary for each test image by considering both image-vs-text and image-vs-image search
2. `rag_summary_image`: This stores the RAG generated summary for each test image by considering only image-vs-image search
2. `rag_summary_text`: This stores the RAG generated summary for each test image by considering only image-vs-text search


The corresponding rag_embed_all, rag_embed_image, rag_embed_text tables store the PLIP embedding of the respective summary.



The `ablation.sql` file provides the SQL statements that analyzes the different RAG generation modes.

### Distance Comparison

In the below table, we show the distribution of distance between RAG summary and ground-truth summary for three different RAG modes: Image & Text Search, Only Image Search, and Only Text Search. Interestingly, it is evident that using only the Image Search is the most optimal choice as it tends to have the lowest distance (which is measured via cosine distance)


| Quantiles | Image & Text Search | Image Search | Text Search |
| --- | --- | --- | --- |
|Q1 | 0.30730692 | **0.27602085** | 0.33469352 |
|Q2 | 0.36665046 | **0.3370711**| 0.39036837 |
|Q3 | 0.4246706 | **0.41243082** | 0.45649058 |

To further probe how these three different methods compare, we also compute the number of images for which a particular method achieves the lowest distance. The results are presented in the below table:

| Technique | Image counts when Technique is most effective |
| --- | --- |
| Image Search | 456 |
| Image & Text Search | 231 
| Text Search | 171

The above table indicates that for 456 images, "Image Search" had the the least cosine distance against ground-truth summary. Hence, statistically, it is the most optimal choice.

Further, using only Text Search is the statistically the least optimal choice as only for 171 queries, was this scheme achieving the minimum distance.

## Known limitations

As evident, the text search is not effective, and when it is incorporated in the summary generation, it drives the summary further away from the ground-truth summary. Hence, enhancing the text summary generation is a priority.

As noted, there is no universal scheme that always performs the best. That is, for 171 input images, Text Search was the best scheme for obtaining the summary closest to ground-truth summary while for 456 images, Image Search was the best scheme. Hence, an interesting question is if this can be predicted based on the image (and potentially some other metadata) up-front, and then we can pick the most optimum scheme for that image.


<!-- ## Project Documentation

Each team should update this README with:

<!-- - Team members and responsibilities -->
<!-- - System architecture and implementation choices -->
<!-- - Installation instructions and dependencies -->
<!-- - Instructions for running the system -->
<!-- - Known limitations -->

## Academic Integrity and LLM Usage

No AI / LLM was used to design the system, the experiments or to aid any part of the development.
