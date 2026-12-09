"""Personal metadata bookmarks, separate from indexed full-text papers."""

import json
from .schemas import ReferenceInput
from .discovery import safe_link
from .storage import encode, now, uid


def list_references(store):
    return [{"id": row["id"], **json.loads(row["payload"]), "saved_at": row["created_at"]}
            for row in store.rows("SELECT * FROM external_references WHERE owner_id='local' ORDER BY created_at DESC LIMIT 500")]


def save_reference(store, record):
    value = ReferenceInput.model_validate(record).model_dump()
    for key in ('url', 'doi'):
        try:
            value[key] = safe_link(value[key])
        except ValueError:
            value[key] = None
    value["authors"] = [a[:200] for a in value["authors"]]
    store.execute("INSERT INTO external_references(id,owner_id,provider,external_id,payload,created_at) VALUES (?,'local',?,?,?,?) ON CONFLICT(owner_id,provider,external_id) DO UPDATE SET payload=excluded.payload", (uid(), value["provider"], value["external_id"], encode(value), now()))
    row = store.one("SELECT * FROM external_references WHERE owner_id='local' AND provider=? AND external_id=?", (value['provider'], value['external_id']))
    return {'id': row['id'], **json.loads(row['payload']), 'saved_at': row['created_at']}
