
import streamlit as st
import numpy as np
import soundfile as sf
from io import BytesIO
from pathlib import Path

from src.voicelock import load_system, prepare_audio, verify, identify

MODELS_DIR = Path("models")

st.set_page_config(
    page_title="Voice Lock",
    page_icon="🔐",
    layout="centered"
)

@st.cache_resource
def get_system():
    return load_system(MODELS_DIR)

def read_audio(audio_file):
    y, sr = sf.read(BytesIO(audio_file.getvalue()), dtype="float32")
    return prepare_audio(y, sr)

def main():
    st.title("🔐 Voice Lock")
    st.write("Système d'authentification et d'identification vocale")

    try:
        system = get_system()
    except Exception as e:
        st.error(f"Erreur de chargement du modèle : {e}")
        return

    # Vérifier que le vrai modèle est disponible
    if system.get("ubm") is None or not any(
        model is not None for model in system.get("speakers", {}).values()
    ):
        st.warning(
            "Le modèle GMM-UBM n'est pas encore disponible. "
            "En attente des fichiers models.zip."
        )
        st.info("L'interface est prête, mais les tests réels ne sont pas encore possibles.")
        return

    threshold = st.slider(
        "Seuil de décision",
        min_value=-2.0,
        max_value=2.0,
        value=float(system["threshold"]),
        step=0.1
    )

    tab1, tab2 = st.tabs(["🎤 Vérification", "🔎 Identification"])

    with tab1:
        st.subheader("Vérifier une identité")
        person = st.selectbox("Personne à vérifier", list(system["speakers"].keys()))

        audio = st.audio_input("Enregistrer votre voix")
        uploaded = st.file_uploader(
            "Ou importer un fichier audio",
            type=["wav", "flac"]
        )

        audio_file = audio if audio is not None else uploaded

        if st.button("Vérifier l'identité"):
            if audio_file is None:
                st.warning("Veuillez enregistrer ou importer un audio.")
            else:
                try:
                    y = read_audio(audio_file)
                    accepted, score = verify(y, person, system, threshold)

                    if accepted:
                        st.success(f"Identité acceptée : {person}")
                    else:
                        st.error("Identité refusée")

                    st.write(f"Score : {score:.4f}")

                except ValueError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Erreur : {e}")

    with tab2:
        st.subheader("Identifier un locuteur")

        audio2 = st.audio_input("Enregistrer une voix")
        uploaded2 = st.file_uploader(
            "Ou importer un autre fichier audio",
            type=["wav", "flac"],
            key="identification_upload"
        )

        audio_file2 = audio2 if audio2 is not None else uploaded2

        if st.button("Identifier le locuteur"):
            if audio_file2 is None:
                st.warning("Veuillez fournir un fichier audio.")
            else:
                try:
                    y = read_audio(audio_file2)
                    name, scores = identify(y, system, threshold)

                    if name is not None:
                        st.success(f"Locuteur identifié : {name}")
                    else:
                        st.error("Locuteur inconnu")

                    st.write("Scores :")
                    st.json(scores)

                except ValueError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Erreur : {e}")

if __name__ == "__main__":
    main()
