# Voice-Lock

## 1. Project Overview

Voice Lock is a speaker authentication system based on voice biometrics. It aims to verify a person's identity or identify a speaker using their voice.

The project uses **MFCC (Mel-Frequency Cepstral Coefficients)** for voice feature extraction and **GMM-UBM (Gaussian Mixture Model – Universal Background Model)** for speaker modeling and recognition.

## 2. Main Features

- **Speaker Verification:** Checks whether a voice belongs to a claimed person.
- **Speaker Identification:** Identifies a speaker among enrolled users.
- **Audio Input:** Supports audio file upload and microphone recording.
- **Performance Evaluation:** Uses metrics such as FAR, FRR, EER and identification accuracy.

## 3. Technologies

- Python
- Streamlit
- Librosa
- NumPy
- SoundFile
- GMM-UBM
- MFCC

## 4. Project Structure

```text
Voice-Lock/
├── app.py
├── src/
│   ├── config.py
│   ├── record.py
│   └── voicelock.py
├── models/
├── data/
├── results/
├── README.md
└── requirements.txt
```

## 5. Installation

Clone the repository:

```bash
git clone https://github.com/Idriss-Mokdadi/Voice-Lock.git
cd Voice-Lock
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 6. Run the Application

```bash
streamlit run app.py
```

The application provides two main interfaces:
- Verification
- Identification

**Note:** The application requires the trained GMM-UBM models to perform real speaker recognition.

## 7. Authors

- Amal Chemakh
- Idriss Mokdadi

## 8. Project Status

<<<<<<< Updated upstream
The application interface and audio recording module have been prepared. Model integration and performance evaluation are in progress.
=======
The application interface and audio recording module have been prepared. Model integration and performance evaluation are in progress.
>>>>>>> Stashed changes
