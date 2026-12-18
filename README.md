# Shahnameh LLM: LoRA Fine-Tuning and RAG on Mistral-7B

A question-answering chatbot for the *Shahnameh* (The Persian Book of Kings), built by adapting
**Mistral-7B-Instruct-v0.2** in two ways:

1. **Fine-tuning** with LoRA on a 4-bit quantized model (QLoRA), trained on 430 synthetic question/answer pairs.
2. **Retrieval-Augmented Generation (RAG)**: the base model answers using the 3 most relevant passages of the
   book, found with MiniLM sentence embeddings.

Final project for ESE 577 (Deep Learning), Stony Brook University, Fall 2025.

## Authors

- Shervin Jarrahi ([@shervin-j](https://github.com/shervin-j))
- Rak Amonpetchsathapon ([@rakamo](https://github.com/rakamo))
- Reza Badpa ([@rezart1427](https://github.com/rezart1427))

## Results

Gemini 2.5 Flash, acting as a grader, scored each answer against the reference answer from 1 (wrong) to 5 (fully correct).

| Question set                   | Base model | Fine-tuned (LoRA) | RAG  |
|--------------------------------|-----------:|------------------:|-----:|
| Training questions (n=20)      | 1.07       | 3.33              | 3.87 |
| Paraphrased questions (n=20)   | 1.13       | 1.60              | 4.07 |
| Human-written questions (n=10) | 1.20       | 3.00              | 4.40 |

Fine-tuning helps a lot on the questions it was trained on and on human-written questions, but only a little on
paraphrased ones. RAG scores highest on all three sets.

## Pipeline

1. **Text**: the English translation by Dick Davis is downloaded from the
   [Internet Archive](https://archive.org/details/shahnameh-the-persian-book-of-kings). The first five stories
   (Keyumars to Zahhak) are extracted and cleaned of page headers, page numbers and OCR artifacts.
2. **Chunking**: lines are merged into 86 blocks of at least 1,500 characters (1,527 on average).
3. **Synthetic data**: Gemini 2.5 Flash writes 5 Q/A pairs per block (430 pairs), then a paraphrased version of
   every question, which is used as the validation set.
4. **Fine-tuning**: Mistral-7B-Instruct-v0.2 loaded in 4-bit NF4 with double quantization; LoRA with r=16,
   alpha=32, dropout 0.1 on the q/k/v/o attention projections (13.6M trainable parameters, 0.19% of 7.26B);
   TRL `SFTTrainer` with a cosine learning-rate schedule, learning rate 2e-4, max length 512, keeping the
   checkpoint with the lowest validation loss.
5. **RAG**: blocks and questions are embedded with
   [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (384 dimensions); the 3
   blocks with the highest cosine similarity are put in the prompt.
6. **Evaluation**: base, fine-tuned and RAG answers are scored 1 to 5 by Gemini.

## Repository layout

```
notebooks/
  1_data_prep.ipynb            download and clean the text, chunk it, generate Q/A pairs and paraphrases with Gemini
  2_finetune_lora.ipynb        QLoRA fine-tuning, loss and learning-rate plots
  3_base_vs_finetuned.ipynb    answer questions with the base and the fine-tuned model side by side
  4_rag.ipynb                  build the embedding index, answer with the base model vs RAG
  5_model_responses.ipynb      add base and fine-tuned answers to any CSV of questions
  6_gemini_judge.ipynb         score base / fine-tuned / RAG answers from 1 to 5 with Gemini
data/
  qa_train.csv                 430 Q/A pairs (question, answer): training set
  qa_eval.csv                  430 paraphrased questions (original, question, answer): validation set
  selected_qa_train_eval.csv   20 questions used to compare the models
  qa_human.csv                 10 human-written questions (question, correct_answer), 2 per story
adapter/
  ESE577_chatbot_adapter_cosine1/   best LoRA adapter, with tokenizer files
results/
  eval_QA_Base_vs_RAG.csv, Human_QA_Base_vs_RAG.csv        base vs RAG answers
  selected_qa_{train,eval}_base_vs_RAG.xlsx                base, fine-tuned, RAG and reference answers side by side
```

The book text itself is not included; notebooks 1 and 4 download it when they run.

## Setup

You need Python 3.10 or newer and an NVIDIA GPU with CUDA (bitsandbytes 4-bit quantization requires one).

```bash
git clone https://github.com/rezart1427/Shahnameh-LLM-LoRA-RAG.git
cd Shahnameh-LLM-LoRA-RAG
pip install -r requirements.txt
```

If pip installs a CPU-only PyTorch, install a CUDA build first from [pytorch.org](https://pytorch.org/get-started/locally/).

- **Mistral weights** are downloaded from [Hugging Face](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2)
  on first use. If the model page asks you to accept its terms, accept them and log in with `huggingface-cli login`.
- **Gemini API key** (notebooks 1 and 6 only): set the `GEMINI_API_KEY` environment variable instead of pasting
  the key into the notebook.

## How to run

Start Jupyter from the `notebooks/` folder: the notebooks use paths relative to it (`../data/`, `../adapter/`).

- **Try the fine-tuned model**: run `3_base_vs_finetuned.ipynb`. It loads the base model and the adapter from
  `adapter/`, answers the 20 selected questions with both, and writes a CSV to `notebooks/test/`. Change the
  question column in the second cell to use the paraphrased or human-written questions instead.
- **RAG**: run `4_rag.ipynb`. It downloads the text, builds the index, and writes base vs RAG answers to
  `notebooks/test/`.
- **Re-train**: run `2_finetune_lora.ipynb`. The notebook is saved with the settings of one of our experiments
  (15 epochs, gradient accumulation 4, saved as `ESE577_chatbot_adapter_cosine10`). The adapter in `adapter/`
  came from **20 epochs, batch size 16, gradient accumulation 1, learning rate 2e-4**, using the checkpoint with
  the lowest validation loss (epoch 6).
- **Re-create the dataset**: run `1_data_prep.ipynb`. It keeps the generated pairs in memory (`qa_pairs_train`,
  `eval_results`); the CSVs in `data/` are the ones from our run, and a new run will produce different questions.
- **Score answers**: `6_gemini_judge.ipynb` expects a table with the columns `original`, `true_answer`,
  `base_model_answer`, `finetuned_model_answer` and `rag_answer`, which is the layout of
  `results/selected_qa_train_base_vs_RAG.xlsx` (read it with `pd.read_excel`). Set the file path in the
  second cell; `5_model_responses.ipynb` also starts with an empty path.

### Using the adapter in your own code

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline
from peft import PeftModel

base = "mistralai/Mistral-7B-Instruct-v0.2"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)

tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(model, "adapter/ESE577_chatbot_adapter_cosine1").eval()
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

question = "Who informed Siamak about the plots against his father, Kayumars?"
prompt = ("<s>[INST] You are an expert Literature tutor. Answer the following question in ONE short sentence "
          f"that is fully correct and directly answers the question.\nQuestion: {question} [/INST]")
print(pipe(prompt, max_new_tokens=80, do_sample=False, return_full_text=False)[0]["generated_text"].strip())
```

## References

- Mistral-7B-Instruct-v0.2: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2
- Shahnameh, The Persian Book of Kings (trans. Dick Davis), Internet Archive:
  https://archive.org/details/shahnameh-the-persian-book-of-kings
- all-MiniLM-L6-v2: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- LoRA: Hu et al., 2021, https://arxiv.org/abs/2106.09685; QLoRA: Dettmers et al., 2023, https://arxiv.org/abs/2305.14314
