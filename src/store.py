import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

from src.config import MODELS_DIR, RESULTS_DIR

ROLES = ("user", "admin")
LOG_FIELDS = ["time", "mode", "claimed", "detected", "score", "accepted", "detail"]


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def model_to_bytes(model):
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    return buffer.getvalue()


def model_from_bytes(data):
    return joblib.load(io.BytesIO(data))


class LocalStore:
    backend = "local"

    def __init__(self, models_dir=MODELS_DIR, results_dir=RESULTS_DIR):
        self.models_dir = Path(models_dir)
        self.speakers_dir = self.models_dir / "speakers"
        self.meta_path = self.models_dir / "people.json"
        self.log_path = Path(results_dir) / "access_log.csv"

    def _meta(self):
        if self.meta_path.is_file():
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        return {}

    def _write_meta(self, meta):
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def people(self):
        meta = self._meta()
        names = sorted(p.stem for p in self.speakers_dir.glob("*.joblib"))
        return [{"name": n, "role": meta.get(n, {}).get("role", "user"), "created": meta.get(n, {}).get("created", ""), "seconds": meta.get(n, {}).get("seconds")} for n in names]

    def load_speakers(self):
        return {p.stem: joblib.load(p) for p in sorted(self.speakers_dir.glob("*.joblib"))}

    def save_person(self, name, model, role="user", seconds=None):
        self.speakers_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, self.speakers_dir / f"{name}.joblib")
        meta = self._meta()
        meta[name] = {"role": role, "created": now_iso(), "seconds": seconds}
        self._write_meta(meta)

    def set_role(self, name, role):
        meta = self._meta()
        meta.setdefault(name, {})["role"] = role
        self._write_meta(meta)

    def delete_person(self, name):
        (self.speakers_dir / f"{name}.joblib").unlink(missing_ok=True)
        meta = self._meta()
        meta.pop(name, None)
        self._write_meta(meta)

    def log(self, entry):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.is_file()
        with self.log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                writer.writeheader()
            writer.writerow({k: entry.get(k, "") for k in LOG_FIELDS} | {"time": now_iso()})

    def read_log(self, limit=500):
        if not self.log_path.is_file():
            return []
        with self.log_path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return rows[::-1][:limit]


class FirebaseStore:
    backend = "firebase"

    def __init__(self, credentials_info, app_name="voicelock"):
        import firebase_admin
        from firebase_admin import credentials, firestore

        try:
            app = firebase_admin.get_app(app_name)
        except ValueError:
            app = firebase_admin.initialize_app(credentials.Certificate(dict(credentials_info)), name=app_name)
        self.db = firestore.client(app)
        self.firestore = firestore
        self.people_ref = self.db.collection("people")
        self.log_ref = self.db.collection("access_log")

    def people(self):
        rows = []
        for doc in self.people_ref.stream():
            d = doc.to_dict()
            created = d.get("created")
            rows.append({"name": doc.id, "role": d.get("role", "user"), "created": created.isoformat(timespec="seconds") if hasattr(created, "isoformat") else str(created or ""), "seconds": d.get("seconds")})
        return sorted(rows, key=lambda r: r["name"])

    def load_speakers(self):
        return {doc.id: model_from_bytes(doc.to_dict()["model"]) for doc in self.people_ref.stream() if doc.to_dict().get("model")}

    def save_person(self, name, model, role="user", seconds=None):
        self.people_ref.document(name).set({"role": role, "created": datetime.now(timezone.utc), "seconds": seconds, "model": model_to_bytes(model)})

    def set_role(self, name, role):
        self.people_ref.document(name).update({"role": role})

    def delete_person(self, name):
        self.people_ref.document(name).delete()

    def log(self, entry):
        self.log_ref.add({k: entry.get(k, "") for k in LOG_FIELDS} | {"time": datetime.now(timezone.utc)})

    def read_log(self, limit=500):
        query = self.log_ref.order_by("time", direction=self.firestore.Query.DESCENDING).limit(limit)
        rows = []
        for doc in query.stream():
            d = doc.to_dict()
            d["time"] = d["time"].isoformat(timespec="seconds") if hasattr(d.get("time"), "isoformat") else str(d.get("time", ""))
            rows.append({k: d.get(k, "") for k in LOG_FIELDS})
        return rows


def get_store(firebase_info=None, models_dir=MODELS_DIR, results_dir=RESULTS_DIR):
    if firebase_info:
        return FirebaseStore(firebase_info)
    return LocalStore(models_dir, results_dir)
