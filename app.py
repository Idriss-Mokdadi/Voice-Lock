
import random
import time

import streamlit as st
import numpy as np
import pandas as pd
import soundfile as sf
from io import BytesIO
from pathlib import Path

from src.accounts import check_admin_credentials, enroll_from_audio, normalize_name
from src.config import PHRASES
from src.store import ROLES, get_store
from src.voicelock import load_system, prepare_audio, verify, identify

MODELS_DIR = Path("models")

st.set_page_config(
    page_title="Voice Lock",
    page_icon="🔐",
    layout="wide"
)


ROLE_LABELS = {"user": "Utilisateur", "admin": "Administrateur"}
MAX_PASSWORD_FAILURES = 5
LOCKOUT_SECONDS = 60
ENROLL_PHRASES = 6


def secret_section(name):
    try:
        return dict(st.secrets[name]) if name in st.secrets else None
    except Exception:
        return None


@st.cache_resource
def get_store_cached():
    return get_store(secret_section("firebase"))


@st.cache_resource
def get_system():
    return load_system(MODELS_DIR, store=get_store_cached())


def refresh_system():
    get_system.clear()


def log_attempt(**entry):
    try:
        get_store_cached().log(entry)
    except Exception as e:
        st.caption(f"Journal indisponible : {e}")


def current_user():
    return st.session_state.get("user")


def login(name, role, method):
    st.session_state["user"] = {"name": name, "role": role, "method": method}


def logout():
    st.session_state.pop("user", None)


def flash(message):
    st.session_state["flash"] = message


def show_flash():
    message = st.session_state.pop("flash", None)
    if message:
        st.success(message)


def voice_login(y, system, required_role=None):
    name, scores = identify(y, system)
    role = system["roles"].get(name, "user") if name else None
    accepted = name is not None and (required_role is None or role == required_role)
    best = max(scores.values()) if scores else float("nan")
    return accepted, name, role, best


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

    show_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs([
        "🎤 Vérification",
        "🔎 Identification",
        "🔓 Connexion vocale",
        "🛠️ Administration"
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
                        log_attempt(mode="verification", claimed=person, score=round(score, 4), accepted=bool(accepted))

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
                        log_attempt(mode="identification", detected=name or "inconnu", score=round(max(scores.values()), 4), accepted=name is not None)

                    else:
                        st.warning(
                            "Analyse audio terminée. "
                            "Identification réelle en attente "
                            "du modèle GMM-UBM."
                        )

                except Exception as e:
                    st.error(f"Erreur : {e}")

    with tab3:
        show_voice_login(system, model_ready)

    with tab4:
        show_admin(system, model_ready)


def show_sidebar():
    with st.sidebar:
        st.header("Session")
        user = current_user()
        if user:
            st.success(f"Connecté : {user['name']}")
            st.write(f"Rôle : {ROLE_LABELS.get(user['role'], user['role'])}")
            st.write(f"Méthode : {user['method']}")
            if st.button("Se déconnecter", key="logout_btn"):
                logout()
                st.rerun()
        else:
            st.info("Non connecté")
        try:
            backend = get_store_cached().backend
        except Exception as e:
            backend = f"erreur ({e})"
        st.caption(f"Stockage des comptes : {backend}")


def show_voice_login(system, model_ready):
    st.subheader("Connexion par la voix")
    user = current_user()
    if user:
        st.success(f"Bienvenue {user['name']} !")
        st.write(f"Vous êtes connecté en tant que **{ROLE_LABELS.get(user['role'], user['role'])}** ({user['method']}).")
        if user["role"] == "admin":
            st.info("Ouvrez l'onglet Administration pour gérer les comptes.")
        return
    if not model_ready:
        st.warning("Connexion impossible : aucun modèle chargé.")
        return
    phrase = st.session_state.setdefault("login_phrase", random.choice(PHRASES))
    st.write("Lisez cette phrase à voix haute (3 à 5 secondes) :")
    st.markdown(f"> **{phrase}**")
    audio = st.audio_input("Enregistrer pour se connecter", key="login_audio")
    if st.button("Se connecter", key="login_btn", type="primary"):
        if audio is None:
            st.warning("Veuillez d'abord vous enregistrer.")
            return
        try:
            y, _, _ = read_audio(audio)
            accepted, name, role, best = voice_login(y, system)
        except ValueError as e:
            st.error(str(e))
            return
        log_attempt(mode="connexion_vocale", detected=name or "inconnu", score=round(best, 4), accepted=accepted)
        if accepted:
            login(name, role, "voix")
            st.session_state.pop("login_phrase", None)
            st.rerun()
        st.error(f"Voix non reconnue (meilleur score {best:.3f}, seuil {system['threshold']:.3f}).")


def password_locked():
    until = st.session_state.get("lock_until", 0)
    return time.time() < until, int(until - time.time())


def show_admin_password_login():
    admin_config = secret_section("admin")
    if not admin_config:
        st.info("Connexion par mot de passe non configurée : ajoutez la section [admin] dans les secrets Streamlit.")
        return
    locked, remaining = password_locked()
    if locked:
        st.error(f"Trop d'échecs. Réessayez dans {remaining} s.")
        return
    with st.form("admin_password_form"):
        username = st.text_input("Identifiant")
        password = st.text_input("Mot de passe", type="password")
        submitted = st.form_submit_button("Se connecter")
    if not submitted:
        return
    ok = check_admin_credentials(username, password, admin_config)
    log_attempt(mode="admin_mot_de_passe", claimed=username.strip().lower(), accepted=ok)
    if ok:
        st.session_state["password_failures"] = 0
        login(username.strip().lower(), "admin", "mot de passe")
        st.rerun()
    failures = st.session_state.get("password_failures", 0) + 1
    st.session_state["password_failures"] = failures
    if failures >= MAX_PASSWORD_FAILURES:
        st.session_state["password_failures"] = 0
        st.session_state["lock_until"] = time.time() + LOCKOUT_SECONDS
    st.error("Identifiant ou mot de passe incorrect.")


def show_admin_voice_login(system, model_ready):
    if not model_ready:
        st.warning("Connexion vocale impossible : aucun modèle chargé.")
        return
    if "admin" not in system["roles"].values():
        st.info("Aucun administrateur n'a encore de voix enregistrée. Connectez-vous par mot de passe, puis donnez le rôle Administrateur à un compte.")
    audio = st.audio_input("Enregistrer la voix de l'administrateur", key="admin_voice_audio")
    if st.button("Se connecter par la voix", key="admin_voice_btn"):
        if audio is None:
            st.warning("Veuillez d'abord vous enregistrer.")
            return
        try:
            y, _, _ = read_audio(audio)
            accepted, name, role, best = voice_login(y, system, required_role="admin")
        except ValueError as e:
            st.error(str(e))
            return
        log_attempt(mode="admin_voix", detected=name or "inconnu", score=round(best, 4), accepted=accepted)
        if accepted:
            login(name, "admin", "voix")
            st.rerun()
        if name is not None:
            st.error(f"{name} est reconnu mais n'est pas administrateur.")
        else:
            st.error(f"Voix non reconnue (meilleur score {best:.3f}).")


def show_admin(system, model_ready):
    st.subheader("Administration")
    user = current_user()
    if not user or user["role"] != "admin":
        method = st.radio("Méthode de connexion", ["Identifiant et mot de passe", "Voix"], horizontal=True, key="admin_method")
        if method == "Voix":
            show_admin_voice_login(system, model_ready)
        else:
            show_admin_password_login()
        return
    show_flash()
    if not model_ready and system is not None and system.get("ubm") is None:
        st.error("UBM introuvable (models/ubm.joblib) : impossible de créer des comptes.")
        return
    new_tab, people_tab, log_tab = st.tabs(["➕ Nouveau compte", "👥 Comptes", "📜 Journal d'accès"])
    with new_tab:
        show_enrollment(system, user)
    with people_tab:
        show_people(user)
    with log_tab:
        show_log()


def show_enrollment(system, user):
    st.write("Créez un compte en enregistrant la voix de la personne (au moins 8 s de parole au total).")
    name_raw = st.text_input("Nom (minuscules, sans espace)", key="enroll_name")
    role = st.selectbox("Rôle", ROLES, format_func=ROLE_LABELS.get, key="enroll_role")
    recordings = []
    cols = st.columns(2)
    for i, phrase in enumerate(PHRASES[:ENROLL_PHRASES]):
        with cols[i % 2]:
            rec = st.audio_input(f"{i + 1}. « {phrase} »", key=f"enroll_rec_{i}")
            if rec is not None:
                recordings.append(rec)
    files = st.file_uploader("Ou importer des fichiers audio", type=["wav", "flac"], accept_multiple_files=True, key="enroll_files")
    replace = st.checkbox("Remplacer la voix si ce nom existe déjà (réenrôlement)", key="enroll_replace")
    if st.button("Créer le compte", key="enroll_btn", type="primary"):
        try:
            name = normalize_name(name_raw)
            if name in system["speakers"] and not replace:
                raise ValueError(f"« {name} » existe déjà : cochez Remplacer pour le réenrôler.")
            sources = recordings + list(files or [])
            if not sources:
                raise ValueError("Aucun enregistrement fourni.")
            audios = [read_audio(f)[0] for f in sources]
            with st.spinner("Adaptation MAP du modèle..."):
                model, seconds, skipped = enroll_from_audio(audios, system["ubm"])
                get_store_cached().save_person(name, model, role, seconds)
        except ValueError as e:
            st.error(str(e))
            return
        action = "réenrôlé" if name in system["speakers"] else "créé"
        log_attempt(mode="admin_enrolement", claimed=name, accepted=True, detail=f"{action}, {len(audios)} audios, {seconds} s, rôle {role}, par {user['name']}")
        refresh_system()
        note = f" ({skipped} fichier(s) sans parole ignoré(s))" if skipped else ""
        flash(f"Compte {name} {action} : {seconds} s de parole{note}.")
        st.rerun()


def show_people(user):
    people = get_store_cached().people()
    if not people:
        st.info("Aucun compte.")
        return
    table = pd.DataFrame(people).rename(columns={"name": "Nom", "role": "Rôle", "created": "Créé le", "seconds": "Parole (s)"})
    table["Rôle"] = table["Rôle"].map(lambda r: ROLE_LABELS.get(r, r))
    st.dataframe(table, hide_index=True, width="stretch")
    names = [p["name"] for p in people]
    name = st.selectbox("Compte à modifier", names, key="people_select")
    current_role = next(p["role"] for p in people if p["name"] == name)
    col1, col2 = st.columns(2)
    with col1:
        new_role = st.selectbox("Nouveau rôle", ROLES, index=ROLES.index(current_role), format_func=ROLE_LABELS.get, key="people_role")
        if st.button("Changer le rôle", key="people_role_btn"):
            get_store_cached().set_role(name, new_role)
            log_attempt(mode="admin_role", claimed=name, accepted=True, detail=f"{current_role} -> {new_role}, par {user['name']}")
            refresh_system()
            flash(f"Rôle de {name} : {ROLE_LABELS[new_role]}.")
            st.rerun()
    with col2:
        confirm = st.checkbox(f"Je confirme la suppression de {name}", key="people_confirm")
        if st.button("Supprimer le compte", key="people_delete_btn", disabled=not confirm):
            get_store_cached().delete_person(name)
            log_attempt(mode="admin_suppression", claimed=name, accepted=True, detail=f"par {user['name']}")
            refresh_system()
            if name == user["name"] and user["method"] == "voix":
                logout()
            flash(f"Compte {name} supprimé.")
            st.rerun()
    st.caption("Pour réenrôler une personne, utilisez l'onglet Nouveau compte avec le même nom et cochez Remplacer.")


def show_log():
    rows = get_store_cached().read_log(500)
    if not rows:
        st.info("Journal vide.")
        return
    log = pd.DataFrame(rows)
    log["accepted"] = log["accepted"].map(lambda v: str(v).lower() in ("true", "1"))
    col1, col2 = st.columns(2)
    modes = col1.multiselect("Type d'accès", sorted(log["mode"].unique()), key="log_modes")
    result = col2.selectbox("Résultat", ["Tous", "Acceptés", "Refusés"], key="log_result")
    if modes:
        log = log[log["mode"].isin(modes)]
    if result != "Tous":
        log = log[log["accepted"] == (result == "Acceptés")]
    st.metric("Tentatives affichées", len(log))
    shown = log.rename(columns={"time": "Date (UTC)", "mode": "Type", "claimed": "Annoncé", "detected": "Détecté", "score": "Score", "accepted": "Accepté", "detail": "Détail"})
    st.dataframe(shown, hide_index=True, width="stretch")
    st.download_button("Télécharger le journal (CSV)", shown.to_csv(index=False).encode("utf-8"), "journal_acces.csv", "text/csv", key="log_download")


if __name__ == "__main__":
    main()
