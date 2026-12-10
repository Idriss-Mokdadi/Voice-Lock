import json
import random
import time
from io import BytesIO

import pandas as pd
import soundfile as sf
import streamlit as st

from src import ui
from src.accounts import check_admin_credentials, enroll_from_audio, normalize_name
from src.config import MODELS_DIR, PHRASES, ROOT
from src.store import ROLES, get_store
from src.voicelock import identify, load_system, prepare_audio, verify

ROLE_LABELS = {"user": "Utilisateur", "admin": "Administrateur"}
MODE_LABELS = {
    "verification": "Vérification",
    "identification": "Identification",
    "connexion_vocale": "Connexion vocale",
    "admin_mot_de_passe": "Admin, mot de passe",
    "admin_voix": "Admin, voix",
    "admin_enrolement": "Création de compte",
    "admin_role": "Changement de rôle",
    "admin_suppression": "Suppression de compte",
}
MAX_PASSWORD_FAILURES = 5
LOCKOUT_SECONDS = 60
ENROLL_PHRASES = 6

st.set_page_config(page_title="Voice Lock", page_icon=":material/graphic_eq:", layout="wide")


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


def system_or_none():
    try:
        return get_system()
    except Exception as e:
        st.error(f"Modèle non chargé : {e}")
        return None


def model_ready(system):
    return system is not None and system.get("ubm") is not None and bool(system.get("speakers"))


def evaluation_info():
    for name in ("evaluation.json", "threshold.json"):
        path = MODELS_DIR / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def log_attempt(**entry):
    try:
        get_store_cached().log(entry)
    except Exception as e:
        ui.caption(f"Journal indisponible : {e}")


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


def dash_number(value, digits):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def read_audio(audio_file):
    y, sr = sf.read(BytesIO(audio_file.getvalue()), dtype="float32")
    duration = len(y) / sr
    return prepare_audio(y, sr), sr, duration


def voice_login(y, system, required_role=None):
    name, scores = identify(y, system)
    role = system["roles"].get(name, "user") if name else None
    accepted = name is not None and (required_role is None or role == required_role)
    best = max(scores.values()) if scores else float("nan")
    return accepted, name, role, best


def audio_source(label, key):
    recorded = st.audio_input(label, key=f"{key}_rec")
    uploaded = st.file_uploader("Ou importer un fichier WAV ou FLAC", type=["wav", "flac"], key=f"{key}_file")
    return recorded if recorded is not None else uploaded


def demo_threshold(system, key):
    with st.expander("Seuil de décision (démonstration)"):
        value = st.slider("Seuil", -2.0, 3.0, float(system["threshold"]), 0.05, key=key)
        ui.caption(f"Seuil enregistré par l'évaluation : {system['threshold']:.3f}. Les connexions utilisent toujours celui-ci.")
    return value


def page_home():
    system = system_or_none()
    info = evaluation_info()
    st.title("Voice Lock")
    ui.lead("Reconnaissance du locuteur par MFCC et GMM-UBM : vérifier une identité, identifier une voix, se connecter en parlant.")
    if model_ready(system):
        people = len(system["speakers"])
        admins = sum(1 for r in system["roles"].values() if r == "admin")
        ui.kpi_strip([
            ("Personnes enrôlées", people, f"dont {admins} admin" if admins else ""),
            ("Seuil de décision", f"{system['threshold']:.2f}", "LLR"),
            ("EER à l'évaluation", f"{100 * info['eer']:.1f}" if "eer" in info else "—", "%" if "eer" in info else ""),
            ("Gaussiennes de l'UBM", system["ubm"].n_components, ""),
        ])
    else:
        st.warning("Aucun modèle chargé : les pages de reconnaissance sont indisponibles.")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.subheader("Comment la voix est reconnue")
        ui.steps([
            ("Détection de la parole.", "Énergie et taux de passages par zéro gardent les zones parlées."),
            ("Coefficients MFCC.", "Préaccentuation, fenêtres de 25 ms, 26 filtres Mel, 13 coefficients avec Δ et ΔΔ, normalisés (CMVN)."),
            ("Modèle du monde (UBM).", "64 gaussiennes apprises sur 20 locuteurs LibriSpeech."),
            ("Modèle de chaque personne.", "Adaptation MAP des moyennes de l'UBM avec 6 phrases."),
            ("Décision.", "Score = log-vraisemblance de la personne moins celle de l'UBM, comparé au seuil."),
        ])
    with right:
        st.subheader("Que voulez-vous faire ?")
        ui.action(PAGES["login"], "Se connecter par la voix", ":material/lock_open:", "Lisez une phrase : le système vous reconnaît sans mot de passe.")
        ui.action(PAGES["verify"], "Vérifier une identité", ":material/verified_user:", "« Je suis X » : la voix est acceptée ou refusée.")
        ui.action(PAGES["identify"], "Identifier une voix", ":material/person_search:", "Qui parle parmi les personnes enrôlées, ou personne inconnue.")
        ui.action(PAGES["admin"], "Administration", ":material/admin_panel_settings:", "Créer des comptes, gérer les voix, consulter le journal.")
    show_evaluation(info)


def show_evaluation(info):
    if not info.get("genuine") or not info.get("impostor"):
        return
    st.subheader("Résultats de l'évaluation")
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        st.altair_chart(ui.score_distribution(info["genuine"], info["impostor"], info["threshold"]), width="stretch", theme=None)
        ui.caption(f"{len(info['genuine'])} essais clients et {len(info['impostor'])} essais imposteurs : aucun score ne tombe du mauvais côté du seuil.")
    with right:
        ui.kpi_strip([
            ("Fausses acceptations", f"{100 * info['far']:.0f}", "%"),
            ("Faux rejets", f"{100 * info['frr']:.0f}", "%"),
        ])
        ui.kpi_strip([
            ("Identification fermée", f"{100 * info['closed_rate']:.0f}", "%"),
            ("Rejet des inconnus", f"{100 * info['open_rate']:.0f}", "%"),
        ])
        ui.caption(f"Tests : {info['n_home_tests']} enregistrements maison et {info['n_unknown_tests']} voix inconnues (LibriSpeech). Corpus réduit : résultats optimistes.")


def page_login():
    system = system_or_none()
    st.title("Connexion vocale")
    user = current_user()
    if user:
        left, right = st.columns([1, 1.25], gap="large")
        with left:
            ui.welcome(user["name"], ROLE_LABELS.get(user["role"], user["role"]), user["method"])
            if user["role"] == "admin":
                st.page_link(PAGES["admin"], label="Ouvrir l'administration", icon=":material/admin_panel_settings:")
            if st.button("Se déconnecter", key="login_logout"):
                logout()
                st.rerun()
        return
    ui.lead("Pas de mot de passe : lisez la phrase affichée, le système reconnaît votre voix parmi les personnes enrôlées.")
    if not model_ready(system):
        st.warning("Connexion impossible : aucun modèle chargé.")
        return
    left, right = st.columns([1, 1.25], gap="large")
    with left.container(border=True):
        phrase = st.session_state.setdefault("login_phrase", random.choice(PHRASES))
        ui.lock_prompt("Lisez cette phrase à voix haute, 3 à 5 secondes", phrase)
        audio = st.audio_input("Enregistrer", key="login_audio", label_visibility="collapsed")
        go = st.button("Se connecter", key="login_btn", type="primary", width="stretch")
        st.button("Autre phrase", key="login_new_phrase", width="stretch", on_click=lambda: st.session_state.pop("login_phrase", None))
        ui.notes([
            "L'enregistrement n'est pas conservé : seuls le nom détecté et le score sont notés dans le journal.",
            "Refusé ? Parlez à 20 cm du micro, dans une pièce calme, pendant 3 à 5 secondes.",
        ])
    with right:
        if not go:
            ui.pending_result(system["threshold"], f"Votre voix est comparée aux {len(system['speakers'])} personnes enrôlées. Le meilleur score doit dépasser le seuil pour ouvrir la session.")
            return
        if audio is None:
            st.warning("Enregistrez-vous d'abord.")
            return
        try:
            y, sr, duration = read_audio(audio)
            accepted, name, role, best = voice_login(y, system)
        except ValueError as e:
            st.error(str(e))
            return
        log_attempt(mode="connexion_vocale", detected=name or "inconnu", score=round(best, 4), accepted=accepted)
        if accepted:
            login(name, role, "voix")
            st.session_state.pop("login_phrase", None)
            st.rerun()
        ui.decision(False, "Voix non reconnue", "Aucune personne enrôlée ne dépasse le seuil.", best, system["threshold"])
    ui.audio_panel(y, sr, duration)


def page_verify():
    system = system_or_none()
    st.title("Vérification")
    ui.lead("Annoncez une identité et parlez : la voix est comparée au modèle de cette personne et au modèle du monde.")
    if not model_ready(system):
        st.warning("Aucun modèle chargé.")
        return
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        person = st.selectbox("Identité annoncée", sorted(system["speakers"]), key="verify_person")
        audio = audio_source("Enregistrer votre voix", "verify")
        threshold = demo_threshold(system, "verify_thr")
        go = st.button("Vérifier", key="verify_btn", type="primary", width="stretch")
    with right:
        if not go:
            ui.pending_result(threshold, "Choisissez l'identité annoncée, enregistrez 3 à 5 secondes de parole, puis cliquez sur Vérifier. Au-dessus du seuil, l'identité est acceptée.")
            return
        if audio is None:
            st.warning("Enregistrez-vous ou importez un fichier.")
            return
        try:
            y, sr, duration = read_audio(audio)
            accepted, score = verify(y, person, system, threshold)
        except ValueError as e:
            st.error(str(e))
            return
        log_attempt(mode="verification", claimed=person, score=round(score, 4), accepted=bool(accepted))
        title = f"C'est bien {person}" if accepted else f"Ce n'est pas {person}"
        ui.decision(accepted, title, "Score au-dessus du seuil : identité confirmée." if accepted else "Score sous le seuil : identité refusée.", score, threshold)
        st.audio(audio)
    ui.audio_panel(y, sr, duration)


def page_identify():
    system = system_or_none()
    st.title("Identification")
    ui.lead("Qui parle ? La voix est comparée à toutes les personnes enrôlées ; sous le seuil, elle est déclarée inconnue.")
    if not model_ready(system):
        st.warning("Aucun modèle chargé.")
        return
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        audio = audio_source("Enregistrer une voix", "identify")
        threshold = demo_threshold(system, "identify_thr")
        go = st.button("Identifier", key="identify_btn", type="primary", width="stretch")
    with right:
        if not go:
            ui.pending_result(threshold, "Enregistrez 3 à 5 secondes de parole, puis cliquez sur Identifier. Le meilleur score désigne la personne ; sous le seuil, la voix est déclarée inconnue.")
            return
        if audio is None:
            st.warning("Enregistrez-vous ou importez un fichier.")
            return
        try:
            y, sr, duration = read_audio(audio)
            name, scores = identify(y, system, threshold)
        except ValueError as e:
            st.error(str(e))
            return
        best_name = max(scores, key=scores.get)
        best = scores[best_name]
        log_attempt(mode="identification", detected=name or "inconnu", score=round(best, 4), accepted=name is not None)
        if name:
            ui.decision(True, name, f"Meilleur score parmi {len(scores)} personnes enrôlées.", best, threshold)
        else:
            ui.decision(False, "Personne inconnue", f"Meilleur score ({best_name}) sous le seuil.", best, threshold)
        st.altair_chart(ui.score_bars(scores, threshold, best_name), width="stretch", theme=None)
        st.audio(audio)
    ui.audio_panel(y, sr, duration)


def password_locked():
    until = st.session_state.get("lock_until", 0)
    return time.time() < until, int(until - time.time())


def admin_password_login():
    admin_config = secret_section("admin")
    if not admin_config:
        st.info("Connexion par mot de passe non configurée : ajoutez la section [admin] dans les secrets Streamlit.")
        return
    locked, remaining = password_locked()
    if locked:
        st.error(f"Trop d'échecs. Réessayez dans {remaining} s.")
        return
    with st.form("admin_password_form", border=False):
        username = st.text_input("Identifiant")
        password = st.text_input("Mot de passe", type="password")
        submitted = st.form_submit_button("Se connecter", type="primary", width="stretch")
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


def admin_voice_login(system):
    if not model_ready(system):
        st.warning("Connexion vocale impossible : aucun modèle chargé.")
        return
    if "admin" not in system["roles"].values():
        st.info("Aucun administrateur n'a de voix enregistrée. Connectez-vous par mot de passe, puis donnez le rôle Administrateur à un compte.")
    phrase = st.session_state.setdefault("admin_phrase", random.choice(PHRASES))
    ui.lock_prompt("Lisez cette phrase", phrase)
    audio = st.audio_input("Enregistrer", key="admin_voice_audio", label_visibility="collapsed")
    clicked = st.button("Se connecter par la voix", key="admin_voice_btn", type="primary", width="stretch")
    ui.notes(["Seuls les comptes ayant le rôle Administrateur peuvent ouvrir cette page par la voix."])
    if not clicked:
        return
    if audio is None:
        st.warning("Enregistrez-vous d'abord.")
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
        st.session_state.pop("admin_phrase", None)
        st.rerun()
    if name is not None:
        ui.decision(False, f"{name} n'est pas administrateur", "La voix est reconnue mais ce compte n'a pas le rôle Administrateur.", best, system["threshold"])
    else:
        ui.decision(False, "Voix non reconnue", "Aucune voix d'administrateur ne dépasse le seuil.", best, system["threshold"])


def page_admin():
    system = system_or_none()
    user = current_user()
    st.title("Administration")
    if not user or user["role"] != "admin":
        ui.lead("Réservé aux administrateurs. Connectez-vous avec votre identifiant ou avec votre voix.")
        left, right = st.columns([1, 1.25], gap="large")
        with left.container(border=True):
            method = st.segmented_control("Méthode", ["Mot de passe", "Voix"], default="Mot de passe", key="admin_method", label_visibility="collapsed")
            if method == "Voix":
                admin_voice_login(system)
            else:
                admin_password_login()
        with right:
            st.markdown("**Ce que permet l'administration**")
            ui.steps([
                ("Créer un compte.", "Six phrases enregistrées dans le navigateur, modèle adapté de l'UBM en quelques secondes."),
                ("Gérer les comptes.", "Changer le rôle, réenrôler une voix, supprimer un compte."),
                ("Suivre les accès.", "Tentatives par jour, taux d'acceptation, journal complet exportable en CSV."),
            ])
            ui.caption(f"Comptes stockés dans : {get_store_cached().backend}.")
        return
    show_flash()
    if system is None or system.get("ubm") is None:
        st.error("UBM introuvable (models/ubm.joblib) : impossible de gérer les comptes.")
        return
    store = get_store_cached()
    log = load_log(store)
    admin_overview(store, log)
    tab_new, tab_people, tab_log = st.tabs(["Nouveau compte", "Comptes", "Journal d'accès"])
    with tab_new:
        admin_enroll(system, user)
    with tab_people:
        admin_people(user)
    with tab_log:
        admin_log(log)


def load_log(store, limit=1000):
    rows = store.read_log(limit)
    log = pd.DataFrame(rows, columns=["time", "mode", "claimed", "detected", "score", "accepted", "detail"])
    if log.empty:
        log["time"] = pd.to_datetime(log["time"], utc=True)
        return log
    log["time"] = pd.to_datetime(log["time"], utc=True, errors="coerce", format="ISO8601")
    log["accepted"] = log["accepted"].map(lambda v: str(v).lower() in ("true", "1"))
    log["score"] = pd.to_numeric(log["score"], errors="coerce")
    return log


def admin_overview(store, log):
    people = store.people()
    admins = sum(1 for p in people if p["role"] == "admin")
    week = log[log["time"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)] if not log.empty else log
    rate = f"{100 * week['accepted'].mean():.0f}" if len(week) else "—"
    last = log["time"].max().tz_convert("Africa/Tunis").strftime("%d/%m %H:%M") if not log.empty else "—"
    ui.kpi_strip([
        ("Comptes", len(people), f"dont {admins} admin" if admins else ""),
        ("Tentatives sur 7 jours", len(week), ""),
        ("Taux d'acceptation sur 7 jours", rate, "%" if len(week) else ""),
        ("Dernière tentative", last, ""),
    ])
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        st.markdown("**Tentatives par jour, 14 derniers jours**")
        st.altair_chart(ui.attempts_chart(log), width="stretch", theme=None)
    with right:
        st.markdown("**Dernières tentatives**")
        if log.empty:
            ui.caption("Aucune tentative enregistrée pour l'instant.")
        else:
            recent = log.head(6).copy()
            recent["Quand"] = recent["time"].dt.tz_convert("Africa/Tunis").dt.strftime("%d/%m %H:%M")
            recent["Type"] = recent["mode"].map(lambda m: MODE_LABELS.get(m, m))
            recent["Qui"] = recent.apply(lambda r: r["detected"] or r["claimed"] or "—", axis=1)
            recent["OK"] = recent["accepted"]
            st.dataframe(
                recent[["Quand", "Type", "Qui", "OK"]],
                hide_index=True,
                width="stretch",
                column_config={"OK": st.column_config.CheckboxColumn("Accepté", width="small")},
            )


def admin_enroll(system, user):
    ui.lead("Enregistrez au moins 8 secondes de parole au total. Six phrases de 3 à 4 secondes suffisent.")
    c1, c2 = st.columns([2, 1])
    name_raw = c1.text_input("Nom (minuscules, sans espace)", key="enroll_name")
    role = c2.selectbox("Rôle", ROLES, format_func=ROLE_LABELS.get, key="enroll_role")
    st.markdown("**Phrases à lire**")
    ui.steps([(f"« {phrase} »", "") for phrase in PHRASES[:ENROLL_PHRASES]])
    recordings = []
    cols = st.columns(3)
    for i in range(ENROLL_PHRASES):
        with cols[i % 3]:
            rec = st.audio_input(f"Phrase {i + 1}", key=f"enroll_rec_{i}")
            if rec is not None:
                recordings.append(rec)
    files = st.file_uploader("Ou importer des fichiers audio", type=["wav", "flac"], accept_multiple_files=True, key="enroll_files")
    replace = st.checkbox("Remplacer la voix si ce nom existe déjà (réenrôlement)", key="enroll_replace")
    if not st.button("Créer le compte", key="enroll_btn", type="primary"):
        return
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


def admin_people(user):
    people = get_store_cached().people()
    if not people:
        ui.caption("Aucun compte.")
        return
    table = pd.DataFrame(people)
    table["created"] = pd.to_datetime(table["created"], utc=True, errors="coerce", format="ISO8601").dt.tz_convert("Africa/Tunis").dt.strftime("%d/%m/%Y %H:%M").fillna("—")
    table["role"] = table["role"].map(lambda r: ROLE_LABELS.get(r, r))
    table["seconds"] = pd.to_numeric(table["seconds"], errors="coerce").map(lambda v: dash_number(v, 1))
    st.dataframe(
        table.rename(columns={"name": "Nom", "role": "Rôle", "created": "Créé le", "seconds": "Parole (s)"}),
        hide_index=True,
        width="stretch",
        column_config={"Parole (s)": st.column_config.TextColumn(alignment="right")},
    )
    ui.caption("— : compte importé avant l'ajout de cette information.")
    names = [p["name"] for p in people]
    name = st.selectbox("Compte à modifier", names, key="people_select")
    current_role = next(p["role"] for p in people if p["name"] == name)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("**Rôle**")
            new_role = st.selectbox("Nouveau rôle", ROLES, index=ROLES.index(current_role), format_func=ROLE_LABELS.get, key="people_role")
            if st.button("Changer le rôle", key="people_role_btn"):
                get_store_cached().set_role(name, new_role)
                log_attempt(mode="admin_role", claimed=name, accepted=True, detail=f"{current_role} -> {new_role}, par {user['name']}")
                refresh_system()
                flash(f"Rôle de {name} : {ROLE_LABELS[new_role]}.")
                st.rerun()
    with c2:
        with st.container(border=True):
            st.markdown("**Supprimer**")
            confirm = st.checkbox(f"Je confirme la suppression de {name}", key="people_confirm")
            if st.button("Supprimer le compte", key="people_delete_btn", disabled=not confirm):
                get_store_cached().delete_person(name)
                log_attempt(mode="admin_suppression", claimed=name, accepted=True, detail=f"par {user['name']}")
                refresh_system()
                if name == user["name"] and user["method"] == "voix":
                    logout()
                flash(f"Compte {name} supprimé.")
                st.rerun()
    ui.caption("Pour réenrôler une personne : onglet Nouveau compte, même nom, cochez Remplacer.")


def admin_log(log):
    if log.empty:
        ui.caption("Journal vide.")
        return
    c1, c2 = st.columns(2)
    modes = c1.multiselect("Type d'accès", sorted(log["mode"].dropna().unique()), format_func=lambda m: MODE_LABELS.get(m, m), key="log_modes")
    result = c2.segmented_control("Résultat", ["Tous", "Acceptés", "Refusés"], default="Tous", key="log_result")
    view = log
    if modes:
        view = view[view["mode"].isin(modes)]
    if result and result != "Tous":
        view = view[view["accepted"] == (result == "Acceptés")]
    shown = view.copy()
    shown["time"] = shown["time"].dt.tz_convert("Africa/Tunis").dt.strftime("%d/%m/%Y %H:%M:%S")
    shown["mode"] = shown["mode"].map(lambda m: MODE_LABELS.get(m, m))
    shown["score"] = shown["score"].map(lambda v: dash_number(v, 3))
    shown[["claimed", "detected", "detail"]] = shown[["claimed", "detected", "detail"]].replace("", "—").fillna("—")
    shown = shown.rename(columns={"time": "Date", "mode": "Type", "claimed": "Annoncé", "detected": "Détecté", "score": "Score", "accepted": "Accepté", "detail": "Détail"})
    ui.caption(f"{len(shown)} tentative(s) affichée(s), heure de Tunis.")
    st.dataframe(shown, hide_index=True, width="stretch", column_config={"Score": st.column_config.TextColumn(alignment="right"), "Accepté": st.column_config.CheckboxColumn()})
    st.download_button("Télécharger le journal (CSV)", shown.to_csv(index=False).encode("utf-8"), "journal_acces.csv", "text/csv", key="log_download")


def sidebar():
    with st.sidebar:
        user = current_user()
        if user:
            st.markdown(f"**{user['name']}**")
            ui.caption(f"{ROLE_LABELS.get(user['role'], user['role'])}, connecté par {user['method']}")
            if st.button("Se déconnecter", key="logout_btn"):
                logout()
                st.rerun()
        else:
            ui.caption("Non connecté")
        try:
            backend = get_store_cached().backend
        except Exception as e:
            backend = f"erreur ({e})"
        ui.caption(f"Comptes stockés : {backend}")


PAGES = {
    "home": st.Page(page_home, title="Accueil", icon=":material/home:", url_path="accueil", default=True),
    "login": st.Page(page_login, title="Connexion vocale", icon=":material/lock_open:", url_path="connexion"),
    "verify": st.Page(page_verify, title="Vérification", icon=":material/verified_user:", url_path="verification"),
    "identify": st.Page(page_identify, title="Identification", icon=":material/person_search:", url_path="identification"),
    "admin": st.Page(page_admin, title="Administration", icon=":material/admin_panel_settings:", url_path="administration"),
}


def main():
    ui.inject_css()
    st.logo(str(ROOT / "assets" / "logo.svg"), size="large")
    navigation = st.navigation(list(PAGES.values()), position="sidebar")
    sidebar()
    navigation.run()


if __name__ == "__main__":
    main()
