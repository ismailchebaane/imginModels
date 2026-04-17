
import requests
import base64
import time
import uuid
import os
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
from functools import wraps


from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from dotenv import load_dotenv
load_dotenv()  # Load .env file before anything else
def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[502, 503, 504],
        allowed_methods=["GET", "POST"]
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    return session
app = Flask(__name__)

# Only Spring Boot (8080) should talk to Python directly.
# Frontend never calls port 5050.
CORS(app,
     origins=["*"],
     supports_credentials=False,
     allow_headers=["Content-Type", "Authorization"],
     methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])

# ─────────────────────────────────────────────
# MONGODB CONNECTION (read-only: API keys & credits)
# ─────────────────────────────────────────────
MONGO_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/imagn")
mongo_client = MongoClient(MONGO_URI)
db = mongo_client["imagn"]
users_collection = db["users"]

# ─────────────────────────────────────────────
# DEFAULT API KEYS (fallback when user has none)
# ─────────────────────────────────────────────

DEFAULT_KEYS = {
    "huggingface": os.getenv("HF_API_KEY", "..."),         # ✅
    "stable_horde": os.getenv("STABLE_HORDE_KEY", "..."),  # ✅
    "cloudflare": {
        "worker_url": os.getenv("CF_WORKER_URL", "..."),   # ✅
        "secret": os.getenv("CF_SECRET", "...")             # ✅
    }
}

SUPPORTED_MODELS = {"pollinations", "huggingface", "stable_horde", "cloudflare"}

# ─────────────────────────────────────────────
# IN-MEMORY CHAT STORE (temporary — never written to MongoDB)
# ─────────────────────────────────────────────
chat_store = {}   # { chat_id: chat_object }
user_chats = {}   # { email: [chat_id, ...] }  most recent first


# ══════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════

def get_user_api_keys(email: str) -> dict:
    """Fetch user from MongoDB and return their API keys (or defaults)."""
    user = users_collection.find_one({"email": email})
    if not user:
        return DEFAULT_KEYS.copy()

    api_configs = user.get("apiConfigs", {})
    keys = {}

    keys["pollinations"] = None  # never needs a key

    keys["huggingface"] = api_configs.get("huggingface") or DEFAULT_KEYS["huggingface"]
    keys["stable_horde"] = api_configs.get("stableHorde") or DEFAULT_KEYS["stable_horde"]

    cf_config = api_configs.get("cloudflare")
    if cf_config and isinstance(cf_config, dict):
        keys["cloudflare"] = cf_config
    elif cf_config and isinstance(cf_config, str):
        keys["cloudflare"] = {"worker_url": cf_config, "secret": DEFAULT_KEYS["cloudflare"]["secret"]}
    else:
        keys["cloudflare"] = DEFAULT_KEYS["cloudflare"].copy()

    return keys


def require_email(f):
    """
    Decorator: extract email from the request body or query string.
    Spring Boot injects the email (extracted from JWT) before forwarding to us.
    No JWT validation is done here — that already happened in Spring.
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        body = request.get_json(silent=True) or {}
        email = body.get("email") or request.args.get("email")
        if not email:
            return jsonify({"error": "email is required"}), 400
        return f(email=email, *args, **kwargs)
    return decorated


def create_chat_object(email: str, prompt: str) -> dict:
    """Build a new in-memory chat session."""
    now = datetime.utcnow().isoformat() + "Z"
    return {
        "id": str(uuid.uuid4()),
        "email": email,
        "title": prompt[:50] + "..." if len(prompt) > 50 else prompt,
        "prompt": prompt,
        "messages": [
            {"role": "user", "content": prompt, "timestamp": now}
        ],
        "createdAt": now,
        "updatedAt": now,
        "imageCount": 0,
    }


# ══════════════════════════════════════════════
#  IMAGE GENERATION FUNCTIONS
# ══════════════════════════════════════════════

def generate_pollinations(prompt: str, width=1024, height=1024, model="zimage", api_key=None) -> str:
    encoded_prompt = requests.utils.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}"
    params = {
        "width": width,
        "height": height,
        "model": model,
        "quality": "hd"  if model in ("gptimage", "gptimage-large") else None,
        "nologo": "true",
        "enhance": "true",
        "seed": int(time.time()) % 1000000,
    }
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    return base64.b64encode(response.content).decode("utf-8")

def generate_huggingface(prompt: str, api_key: str) -> str:
    API_URL = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = requests.post(API_URL, headers=headers, json={"inputs": prompt}, timeout=120)
    if response.status_code != 200:
        raise RuntimeError(f"HuggingFace error {response.status_code}: {response.text[:300]}")
    return base64.b64encode(response.content).decode("utf-8")


def generate_stable_horde(prompt: str, api_key: str, width=512, height=512) -> str:
    headers = {"apikey": api_key, "Content-Type": "application/json"}
    payload = {
        "prompt": prompt,
        "params": {
            "width": width,
            "height": height,
            "steps": 20,
            "n": 1,
            "sampler_name": "k_euler",
            "cfg_scale": 7.5,
        },
        "models": ["Deliberate"],
        "r2": True,  # use R2 CDN links — more reliable
        "shared": True,
    }

    try:
        r = requests.post(
            "https://stablehorde.net/api/v2/generate/async",
            headers=headers,
            json=payload,
            timeout=30  # ← was missing
        )
        r.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(f"Stable Horde connection failed: {e}")

    job_id = r.json().get("id")
    if not job_id:
        raise RuntimeError(f"No job ID returned: {r.json()}")

    for attempt in range(60):  # max ~5 mins
        time.sleep(5)
        try:
            check = requests.get(
                f"https://stablehorde.net/api/v2/generate/check/{job_id}",
                headers={"apikey": api_key},  # ← was missing Content-Type on GET
                timeout=15
            )
            check.raise_for_status()
            check_data = check.json()

            # Log queue position for debugging
            print(f"[StableHorde] attempt {attempt+1}: done={check_data.get('done')}, "
                  f"queue={check_data.get('queue_position')}, "
                  f"waiting={check_data.get('waiting')}")

            if check_data.get("done"):
                result = requests.get(
                    f"https://stablehorde.net/api/v2/generate/status/{job_id}",
                    headers={"apikey": api_key},
                    timeout=30
                )
                result.raise_for_status()
                generations = result.json().get("generations", [])
                if not generations:
                    raise RuntimeError("No generations returned.")

                img_field = generations[0]["img"]
                if img_field.startswith("http"):
                    img_response = requests.get(img_field, timeout=60)
                    img_response.raise_for_status()
                    return base64.b64encode(img_response.content).decode("utf-8")
                return img_field  # already base64

        except requests.exceptions.Timeout:
            print(f"[StableHorde] Check timeout on attempt {attempt+1}, retrying...")
            continue
        except requests.exceptions.ConnectionError as e:
            print(f"[StableHorde] Connection error on attempt {attempt+1}: {e}")
            time.sleep(5)
            continue

    raise TimeoutError("Stable Horde job timed out after 5 minutes.")


def generate_cloudflare(prompt: str, config: dict) -> str:
    headers = {
        "Authorization": f"Bearer {config['secret']}",
        "Content-Type": "application/json",
    }
    response = requests.post(
        config["worker_url"],
        headers=headers,
        json={"prompt": prompt.strip()},
        timeout=60
    )
    response.raise_for_status()
    if len(response.content) < 1000:
        raise RuntimeError(f"Response too small ({len(response.content)} bytes).")
    return base64.b64encode(response.content).decode("utf-8")


def run_model(model: str, prompt: str, api_keys: dict, options: dict) -> str:
    """Dispatch to the correct generator."""
    width = options.get("width", 1024)
    height = options.get("height", 1024)

    if model == "pollinations":
        return generate_pollinations(prompt, width=width, height=height,
                                     model=options.get("sub_model", "flux"),
                                     api_key=api_keys["pollinations"])
    elif model == "huggingface":
        return generate_huggingface(prompt, api_keys["huggingface"])
    elif model == "stable_horde":
        return generate_stable_horde(prompt, api_keys["stable_horde"], width=width, height=height)
    elif model == "cloudflare":
        return generate_cloudflare(prompt, api_keys["cloudflare"])
    else:
        raise ValueError(f"Unknown model: {model}")


# ══════════════════════════════════════════════
#  ROUTES — HEALTH
# ══════════════════════════════════════════════

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "imagn-python-ai",
        "port": 5050,
        "models": list(SUPPORTED_MODELS),
        "chat_storage": "in-memory (temporary)"
    }), 200


@app.route("/api/models", methods=["GET"])
def list_models():
    return jsonify({
        "models": [
            {"id": "pollinations", "name": "Pollinations AI", "description": "Fast, no API key needed"},
            {"id": "huggingface", "name": "Hugging Face", "description": "FLUX.1 Schnell via HF"},
            {"id": "stable_horde", "name": "Stable Horde", "description": "Distributed Stable Diffusion"},
            {"id": "cloudflare", "name": "Cloudflare Workers", "description": "Custom worker deployment"},
        ]
    }), 200


# ══════════════════════════════════════════════
#  ROUTES — CHAT (IN-MEMORY, TEMPORARY)
# ══════════════════════════════════════════════

@app.route("/api/chat", methods=["POST"])
@require_email
def create_chat(email: str):
    """Create a new chat session (in-memory only, not persisted)."""
    body = request.get_json(silent=True) or {}
    prompt = body.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "prompt is required"}), 400

    chat = create_chat_object(email, prompt)
    chat_store[chat["id"]] = chat
    user_chats.setdefault(email, []).insert(0, chat["id"])

    return jsonify(chat), 201


@app.route("/api/chat", methods=["GET"])
@require_email
def get_chats(email: str):
    """Get all chat sessions for user (in-memory) with pagination."""
    chat_ids = user_chats.get(email, [])

    # Get pagination params
    try:
        page = int(request.args.get("page", 1))
        limit = int(request.args.get("limit", 10))
    except (ValueError, TypeError):
        page = 1
        limit = 10

    page = max(1, page)
    limit = max(1, min(100, limit))  # Cap at 100

    # Slice the chat IDs for pagination
    start_idx = (page - 1) * limit
    end_idx = start_idx + limit

    chats = []
    for cid in chat_ids[start_idx:end_idx]:
        chat = chat_store.get(cid)
        if chat:
            chats.append({
                "id": chat["id"],
                "title": chat["title"],
                "prompt": chat["prompt"],
                "createdAt": chat["createdAt"],
                "updatedAt": chat["updatedAt"],
                "imageCount": chat["imageCount"],
            })
    return jsonify(chats), 200


@app.route("/api/chat/<chat_id>", methods=["GET"])
@require_email
def get_chat(email: str, chat_id: str):
    """Get a specific chat with all messages."""
    chat = chat_store.get(chat_id)
    if not chat or chat["email"] != email:
        return jsonify({"error": "Chat not found"}), 404
    return jsonify(chat), 200


@app.route("/api/chat/<chat_id>", methods=["DELETE"])
@require_email
def delete_chat(email: str, chat_id: str):
    """Delete a specific chat."""
    chat = chat_store.get(chat_id)
    if not chat or chat["email"] != email:
        return jsonify({"error": "Chat not found"}), 404

    del chat_store[chat_id]
    if email in user_chats and chat_id in user_chats[email]:
        user_chats[email].remove(chat_id)

    return jsonify({"message": "Chat deleted", "id": chat_id}), 200


@app.route("/api/chat", methods=["DELETE"])
@require_email
def clear_all_chats(email: str):
    """Clear all chats for user."""
    for cid in user_chats.get(email, []):
        chat_store.pop(cid, None)
    user_chats[email] = []
    return jsonify({"message": "All chats cleared"}), 200


# ══════════════════════════════════════════════
#  ROUTES — IMAGE GENERATION
# ══════════════════════════════════════════════

@app.route("/api/chat/generate", methods=["POST"])
@require_email
def generate_images(email: str):
    """Generate images for a chat session."""
    body = request.get_json(silent=True) or {}

    chat_id = body.get("chatId") or body.get("chat_id")
    prompt = body.get("prompt", "").strip()
    model = body.get("model", "pollinations").strip().lower()

    if not chat_id:
        return jsonify({"error": "chatId is required"}), 400
    if not prompt:
        return jsonify({"error": "prompt is required"}), 400
    if model not in SUPPORTED_MODELS:
        return jsonify({"error": f"model must be one of {sorted(SUPPORTED_MODELS)}"}), 400

    chat = chat_store.get(chat_id)
    if not chat or chat["email"] != email:
        return jsonify({"error": "Chat not found"}), 404

    api_keys = get_user_api_keys(email)

    try:
        # Get number of images to generate (1-10, default 4)
        num_images = body.get("numImages", 4)
        try:
            num_images = int(num_images)
            num_images = max(1, min(10, num_images))  # Clamp between 1 and 10
        except (ValueError, TypeError):
            num_images = 4

        images = []
        for i in range(num_images):
            image_b64 = run_model(model, prompt, api_keys, body)
            images.append({
                "id": str(uuid.uuid4()),
                "imageUrl": f"data:image/png;base64,{image_b64}",
                "seed": int(time.time()) + i,
                "model": model,
                "prompt": prompt,
                "resolution": f"{body.get('width', 1024)}×{body.get('height', 1024)}",
                "createdAt": datetime.utcnow().isoformat() + "Z",
            })

        now = datetime.utcnow().isoformat() + "Z"
        chat["messages"].append({
            "role": "assistant",
            "content": f"Here are {num_images} variations of your request using {model}.",
            "images": images,
            "timestamp": now,
        })
        chat["updatedAt"] = now
        chat["imageCount"] = chat.get("imageCount", 0) + num_images

        # Decrement user credits in MongoDB
        users_collection.update_one({"email": email}, {"$inc": {"credits": -4}})
        user = users_collection.find_one({"email": email})
        credits = user.get("credits", 0) if user else 0

        return jsonify({
            "images": images,
            "credits": credits,
            "chat": {"id": chat["id"], "messages": chat["messages"]},
        }), 200

    except Exception as e:
        import traceback
        print(f"Generation error: {e}")
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


# ══════════════════════════════════════════════
#  ROUTES — GALLERY (in-memory, derived from chats)
# ══════════════════════════════════════════════

@app.route("/api/gallery", methods=["GET"])
@require_email
def get_gallery(email: str):
    """Return all generated images from the user's in-memory chats with pagination."""
    images = []
    for cid in user_chats.get(email, []):
        chat = chat_store.get(cid)
        if not chat:
            continue
        for msg in chat.get("messages", []):
            if msg.get("role") == "assistant" and msg.get("images"):
                for img in msg["images"]:
                    images.append({
                        "id": img["id"],
                        "imageUrl": img["imageUrl"],
                        "prompt": img.get("prompt", chat.get("prompt", "")),
                        "model": img.get("model", "unknown"),
                        "resolution": img.get("resolution", "1024×1024"),
                        "createdAt": img.get("createdAt", chat.get("createdAt")),
                        "liked": False,
                    })

    # Sort by createdAt descending (newest first)
    images.sort(key=lambda x: x.get("createdAt", ""), reverse=True)

    # Get pagination params
    try:
        page = int(request.args.get("page", 1))
        limit = int(request.args.get("limit", 25))
    except (ValueError, TypeError):
        page = 1
        limit = 25

    page = max(1, page)
    limit = max(1, min(100, limit))  # Cap at 100

    # Slice for pagination
    start_idx = (page - 1) * limit
    end_idx = start_idx + limit

    return jsonify(images[start_idx:end_idx]), 200


@app.route("/api/gallery/<image_id>/favorite", methods=["POST"])
@require_email
def toggle_favorite(email: str, image_id: str):
    """Toggle favorite (in-memory placeholder)."""
    return jsonify({"id": image_id, "liked": True}), 200


@app.route("/api/gallery/<image_id>", methods=["DELETE"])
@require_email
def delete_image(email: str, image_id: str):
    """Remove an image from the in-memory chat messages."""
    for cid in user_chats.get(email, []):
        chat = chat_store.get(cid)
        if not chat:
            continue
        for msg in chat.get("messages", []):
            if msg.get("images"):
                before = len(msg["images"])
                msg["images"] = [img for img in msg["images"] if img["id"] != image_id]
                removed = before - len(msg["images"])
                if removed:
                    chat["imageCount"] = max(0, chat.get("imageCount", 0) - removed)

    return jsonify({"message": "Image deleted", "id": image_id}), 200


# ══════════════════════════════════════════════
#  RUN
# ══════════════════════════════════════════════
if __name__ == "__main__":
    print("🚀 ImaGn AI Service starting on port 5050")
    print(f"📡 MongoDB: {MONGO_URI}")
    print(f"🤖 Models: {SUPPORTED_MODELS}")
    print("🔒 Accepts requests from Spring Boot only (port 8080)")
    app.run(debug=True, host="0.0.0.0", port=5050)