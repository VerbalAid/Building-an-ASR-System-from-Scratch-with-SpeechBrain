# Automatic Speech Recognition with SpeechBrain

This repository contains a practical implementation of an end-to-end Automatic Speech Recognition (ASR) system using the SpeechBrain toolkit. The project covers the complete ASR pipeline including data preparation, tokenizer training, language model training, speech recognizer training, decoding, and inference.

The lab is based on SpeechBrain’s speech recognition framework and uses the Mini-LibriSpeech dataset for experimentation.

---

# Project Overview

The objective of this lab is to understand how modern neural ASR systems are built and trained using deep learning techniques.

The implemented system includes:

* Speech feature extraction
* Data augmentation
* Tokenizer training
* Language model training
* Encoder-decoder ASR architecture
* CTC training
* Beam search decoding
* Speech recognition inference

The ASR model is built using SpeechBrain and pretrained Hugging Face models.

---

# Topics Covered

## Speech Processing Features

* STFT (Short-Time Fourier Transform)
* Spectrograms
* FBANK features
* MFCC features

## Data Augmentation

* Time dropout
* Frequency dropout
* Speed perturbation
* Noise injection
* Reverberation

## ASR Architectures

* CTC (Connectionist Temporal Classification)
* Encoder-Decoder with Attention
* Transducers
* Autoregressive decoding

## Decoding Techniques

* Greedy Search
* Beam Search
* Beam Search + Language Model

## Language Modeling

* RNN-based Language Models
* Token prediction
* Shallow Fusion

## Tokenization

* Character tokens
* Byte Pair Encoding (BPE)
* SentencePiece tokenizer

---

# System Architecture

The ASR pipeline follows these stages:

1. Audio preprocessing and augmentation
2. Feature extraction
3. Encoder network
4. Attention-based decoder
5. CTC loss computation
6. Beam search decoding
7. Language model rescoring

---

# Dataset

The project uses:

* Mini-LibriSpeech dataset
* Custom speech recordings for inference testing

Mini-LibriSpeech is a lightweight subset of LibriSpeech used for educational and experimental purposes.

---

# Technologies Used

* Python
* SpeechBrain
* PyTorch
* Hugging Face
* SentencePiece
* CUDA / GPU Training

---

# Training Pipeline

## 1. Data Preparation

Create JSON/CSV manifest files containing:

* Audio paths
* Audio duration
* Transcriptions

## 2. Tokenizer Training

Train a BPE or character tokenizer using SentencePiece.

## 3. Language Model Training

Train an RNN-based language model for rescoring during decoding.

## 4. ASR Training

Train an attention-based CRDNN ASR model jointly with:

* CTC loss
* Attention decoder

## 5. Inference

Perform speech-to-text transcription on custom audio recordings.

---

# Example Commands

## Train Tokenizer

```bash
python train.py tokenizer.yaml
```

## Train Language Model

```bash
python train.py RNNLM.yaml
```

## Train ASR Model

```bash
python train.py train.yaml --batch_size=2
```

## Run Inference

```python
from speechbrain.inference.ASR import EncoderDecoderASR

asr_model = EncoderDecoderASR.from_hparams(
    source="speechbrain/asr-crdnn-rnnlm-librispeech"
)

text = asr_model.transcribe_file("audio.wav")
print(text)
```

---

# Key Learning Outcomes

After completing this lab, you will understand:

* How modern ASR systems work
* The role of CTC and attention in speech recognition
* Beam search decoding
* Tokenization strategies for ASR
* Language model integration
* Speech feature extraction techniques
* Neural network training for speech tasks

---

# Results

The system was evaluated using:

* Validation loss
* Word Error Rate (WER)
* Custom speech recordings

Performance analysis included:

* Substitution errors
* Deletion errors
* Insertion errors
* OOV (Out-of-Vocabulary) word handling

---

# References

* SpeechBrain Documentation
  https://speechbrain.github.io/

* Hugging Face Models
  https://huggingface.co/

* LibriSpeech Dataset
  https://www.openslr.org/12

---

# Acknowledgements

This project is based on the SpeechBrain ASR tutorial and academic lab material focused on building neural Automatic Speech Recognition systems from scratch.
