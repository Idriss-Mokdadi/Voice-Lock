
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
    layout="wide"
)


@st.cache_resource
def get_system():
    return load_system(MODELS_DIR)


def read_audio(audio_file):
    y, sr = sf.read(
        BytesIO(audio_file.getvalue()),
        dtype="float32"
    )

    duration = len(y) / sr
    original_sr = sr

    y = prepare_audio(y, sr)

    return y, original_sr, duration


def show_audio_analysis(y, sr, duration):
    st.subheader("Analyse audio")

    col1, col2, col3 = st.columns(3)

    col1.metric("Durée", f"{duration:.2f} s")
    col2.metric("Fréquence originale", f"{sr} Hz")
    col3.metric("Fréquence traitée", "16000 Hz")

    st.write("Visualisation du signal vocal")

    # Limiter le nombre de points affichés
    step = max(1, len(y) // 3000)
    st.line_chart(y[::step])


def main():

    st.title("🔐 Voice Lock")
    st.write(
        "Système intelligent d'authentification "
        "et d'identification vocale."
    )

    st.markdown("---")

    try:
        system = get_system()
    except Exception as e:
        system = None
        st.warning(f"Modèle non chargé : {e}")

    model_ready = (
        system is not None
        and system.get("ubm") is not None
        and any(
            model is not None
            for model in system.get("speakers", {}).values()
        )
    )

    if model_ready:
        st.success("Modèle GMM-UBM disponible.")
        threshold = st.slider(
            "Seuil de décision",
            -2.0,
            2.0,
            float(system["threshold"]),
            0.1
        )
    else:
        st.info(
            "Mode démonstration : le modèle GMM-UBM "
            "sera intégré après réception de models.zip."
        )
        threshold = None

    tab1, tab2 = st.tabs([
        "🎤 Vérification",
        "🔎 Identification"
    ])

    # VERIFICATION
    with tab1:
        st.subheader("Vérification du locuteur")

        people = (
            list(system["speakers"].keys())
            if model_ready else ["Amal", "Idriss"]
        )

        person = st.selectbox(
            "Identité annoncée",
            people
        )

        audio = st.audio_input("Enregistrer votre voix")

        uploaded = st.file_uploader(
            "Ou importer un fichier audio",
            type=["wav", "flac"],
            key="verify_upload"
        )

        audio_file = audio if audio is not None else uploaded

        if st.button("Analyser / Vérifier", key="verify_btn"):

            if audio_file is None:
                st.warning("Veuillez fournir un enregistrement.")

            else:
                try:
                    y, sr, duration = read_audio(audio_file)

                    st.audio(audio_file)

                    show_audio_analysis(y, sr, duration)

                    if model_ready:
                        accepted, score = verify(
                            y, person, system, threshold
                        )

                        if accepted:
                            st.success(
                                f"Identité acceptée : {person}"
                            )
                        else:
                            st.error("Identité refusée")

                        st.metric("Score", f"{score:.4f}")

                    else:
                        st.warning(
                            "Analyse audio terminée. "
                            "Authentification réelle en attente "
                            "du modèle GMM-UBM."
                        )

                except Exception as e:
                    st.error(f"Erreur : {e}")

    # IDENTIFICATION
    with tab2:
        st.subheader("Identification du locuteur")

        audio2 = st.audio_input(
            "Enregistrer une voix",
            key="identify_audio"
        )

        uploaded2 = st.file_uploader(
            "Ou importer un fichier audio",
            type=["wav", "flac"],
            key="identify_upload"
        )

        audio_file2 = (
            audio2 if audio2 is not None else uploaded2
        )

        if st.button("Analyser / Identifier", key="identify_btn"):

            if audio_file2 is None:
                st.warning("Veuillez fournir un enregistrement.")

            else:
                try:
                    y, sr, duration = read_audio(audio_file2)

                    st.audio(audio_file2)

                    show_audio_analysis(y, sr, duration)

                    if model_ready:
                        name, scores = identify(
                            y, system, threshold
                        )

                        if name is not None:
                            st.success(
                                f"Locuteur identifié : {name}"
                            )
                        else:
                            st.error("Locuteur inconnu")

                        st.write("Scores :")
                        st.json(scores)

                    else:
                        st.warning(
                            "Analyse audio terminée. "
                            "Identification réelle en attente "
                            "du modèle GMM-UBM."
                        )

                except Exception as e:
                    st.error(f"Erreur : {e}")


if __name__ == "__main__":
    main()
