import os
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi import File
from fastapi import Form
from fastapi import HTTPException
from fastapi import UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from web3 import Web3

from .dynamic_royalty import TrendMetrics, royalty_engine
from .license_price_ai import TrackFeatures, ai_engine
from .onchain import (
    eth_to_wei_decimal,
    get_voice_model_onchain,
    purchase_voice_generation_onchain,
    register_voice_model_onchain,
    update_license_price_onchain,
)
from .oracle import (
    sign_ai_validation,
    sign_dynamic_royalty_update,
    submit_royalty_update_onchain,
    submit_validation_onchain,
)
from .recommendation_engine import PurchaseRecord, fetch_license_purchases_from_chain, reco_engine


app = FastAPI(title="SoundBlock AI Service", version="0.1.0")
fingerprinter = None
store = None


def _ensure_fingerprint_engine() -> tuple[Any, Any]:
    global fingerprinter, store
    if fingerprinter is None or store is None:
        try:
            from .fingerprinting import AudioFingerprinter, FingerprintStore
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"fingerprint dependencies missing (install librosa/tensorflow): {exc}",
            ) from exc

        fingerprinter = AudioFingerprinter()
        store = FingerprintStore(Path(__file__).resolve().parent / "data" / "fingerprints.json")

    return fingerprinter, store


class RecommendRequest(BaseModel):
    plays_7d: int = Field(ge=0)
    likes_7d: int = Field(ge=0)
    saves_7d: int = Field(ge=0)
    completion_rate: float = Field(ge=0.0, le=1.0)
    genre_popularity: float = Field(ge=0.0, le=1.0)
    social_trend: float = Field(ge=0.0, le=1.0)
    creator_reputation: float = Field(ge=0.0, le=1.0)
    collaborator_count: int = Field(ge=0, default=0)


class ApplyPriceRequest(RecommendRequest):
    rpc_url: str
    contract_address: str
    token_id: int = Field(ge=1)
    chain_id: int | None = Field(default=None, ge=1)
    private_key: str | None = None


class OracleSignRequest(BaseModel):
    contract_address: str
    chain_id: int = Field(ge=1)
    token_id: int = Field(ge=1)
    approved: bool
    deadline: int = Field(ge=1)
    private_key: str | None = None


class OracleSubmitRequest(BaseModel):
    rpc_url: str
    contract_address: str
    chain_id: int | None = Field(default=None, ge=1)
    token_id: int = Field(ge=1)
    approved: bool
    deadline: int = Field(ge=1)
    signature: str
    relayer_private_key: str | None = None


class DynamicRoyaltyEvaluateRequest(BaseModel):
    total_plays: int = Field(ge=0)
    social_engagement_score: float = Field(ge=0.0, le=1.0)
    platform_popularity_score: float = Field(ge=0.0, le=1.0)
    current_creator_bps: int = Field(ge=0, le=10_000)
    max_creator_bps: int = Field(default=9500, ge=0, le=10_000)


class DynamicRoyaltyApplyRequest(DynamicRoyaltyEvaluateRequest):
    rpc_url: str
    contract_address: str
    token_id: int = Field(ge=1)
    chain_id: int | None = Field(default=None, ge=1)
    deadline_seconds: int = Field(default=900, ge=60, le=86_400)
    oracle_private_key: str | None = None
    relayer_private_key: str | None = None


class PurchaseItem(BaseModel):
    wallet: str
    token_id: int = Field(ge=1)


class TrainRecommendationsRequest(BaseModel):
    purchases: list[PurchaseItem]
    latent_dim: int = Field(default=16, ge=1, le=128)


class TrainFromChainRequest(BaseModel):
    rpc_url: str
    contract_address: str
    from_block: int = Field(default=0, ge=0)
    to_block: int | str = "latest"
    latent_dim: int = Field(default=16, ge=1, le=128)


class VoiceModelRegisterRequest(BaseModel):
    rpc_url: str
    contract_address: str
    model_uri: str
    generation_price_eth: float = Field(gt=0)
    owner_share_bps: int = Field(default=8500, ge=1, le=10_000)
    chain_id: int | None = Field(default=None, ge=1)
    private_key: str | None = None


class VoiceGenerationRequest(BaseModel):
    rpc_url: str
    contract_address: str
    voice_model_id: int = Field(ge=1)
    prompt: str = Field(min_length=5)
    style_hint: str = Field(default="")
    chain_id: int | None = Field(default=None, ge=1)
    private_key: str | None = None


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs", status_code=307)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/recommend")
def recommend(payload: RecommendRequest) -> dict:
    features = TrackFeatures(
        plays_7d=payload.plays_7d,
        likes_7d=payload.likes_7d,
        saves_7d=payload.saves_7d,
        completion_rate=payload.completion_rate,
        genre_popularity=payload.genre_popularity,
        social_trend=payload.social_trend,
        creator_reputation=payload.creator_reputation,
    )

    pricing = ai_engine.recommend_price_eth(features)
    split = ai_engine.suggest_split_bps(
        collaborator_count=payload.collaborator_count,
        creator_reputation=payload.creator_reputation,
    )

    return {
        "pricing": pricing,
        "suggested_split": split,
    }


@app.post("/apply-price")
def apply_price(payload: ApplyPriceRequest) -> dict:
    try:
        features = TrackFeatures(
            plays_7d=payload.plays_7d,
            likes_7d=payload.likes_7d,
            saves_7d=payload.saves_7d,
            completion_rate=payload.completion_rate,
            genre_popularity=payload.genre_popularity,
            social_trend=payload.social_trend,
            creator_reputation=payload.creator_reputation,
        )

        pricing = ai_engine.recommend_price_eth(features)
        recommended_price_eth = pricing["recommended_price_eth"]
        applied_price_wei = eth_to_wei_decimal(recommended_price_eth)

        tx = update_license_price_onchain(
            rpc_url=payload.rpc_url,
            contract_address=payload.contract_address,
            token_id=payload.token_id,
            new_price_wei=applied_price_wei,
            private_key=payload.private_key,
            chain_id=payload.chain_id,
        )

        return {
            "pricing": pricing,
            "applied_price_eth": recommended_price_eth,
            "applied_price_wei": applied_price_wei,
            "transaction": tx,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"apply price failed: {exc}") from exc


@app.post("/oracle/sign-validation")
def oracle_sign_validation(payload: OracleSignRequest) -> dict:
    try:
        return sign_ai_validation(
            contract_address=payload.contract_address,
            chain_id=payload.chain_id,
            token_id=payload.token_id,
            approved=payload.approved,
            deadline=payload.deadline,
            private_key=payload.private_key,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"oracle signing failed: {exc}") from exc


@app.post("/oracle/submit-validation")
def oracle_submit_validation(payload: OracleSubmitRequest) -> dict:
    try:
        return submit_validation_onchain(
            rpc_url=payload.rpc_url,
            contract_address=payload.contract_address,
            token_id=payload.token_id,
            approved=payload.approved,
            deadline=payload.deadline,
            signature=payload.signature,
            relayer_private_key=payload.relayer_private_key,
            chain_id=payload.chain_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"oracle submit failed: {exc}") from exc


@app.post("/royalty/evaluate")
def evaluate_dynamic_royalty(payload: DynamicRoyaltyEvaluateRequest) -> dict:
    try:
        metrics = TrendMetrics(
            total_plays=payload.total_plays,
            social_engagement_score=payload.social_engagement_score,
            platform_popularity_score=payload.platform_popularity_score,
            current_creator_bps=payload.current_creator_bps,
            max_creator_bps=payload.max_creator_bps,
        )
        return royalty_engine.evaluate(metrics)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"royalty evaluate failed: {exc}") from exc


@app.post("/royalty/apply-dynamic")
def apply_dynamic_royalty(payload: DynamicRoyaltyApplyRequest) -> dict:
    try:
        metrics = TrendMetrics(
            total_plays=payload.total_plays,
            social_engagement_score=payload.social_engagement_score,
            platform_popularity_score=payload.platform_popularity_score,
            current_creator_bps=payload.current_creator_bps,
            max_creator_bps=payload.max_creator_bps,
        )
        decision: dict[str, Any] = royalty_engine.evaluate(metrics)

        if not decision["should_update"]:
            return {
                "decision": decision,
                "applied": False,
                "message": "threshold not reached; no on-chain royalty update submitted",
            }

        now_ts = int(time.time())
        deadline = now_ts + payload.deadline_seconds
        target_raw = decision.get("target_creator_bps")
        if not isinstance(target_raw, int):
            raise ValueError("invalid target_creator_bps from engine")
        target_bps = target_raw

        signed = sign_dynamic_royalty_update(
            contract_address=payload.contract_address,
            chain_id=payload.chain_id if payload.chain_id is not None else 1,
            token_id=payload.token_id,
            new_creator_bps=target_bps,
            deadline=deadline,
            private_key=payload.oracle_private_key,
        )

        tx = submit_royalty_update_onchain(
            rpc_url=payload.rpc_url,
            contract_address=payload.contract_address,
            token_id=payload.token_id,
            new_creator_bps=target_bps,
            deadline=deadline,
            signature=signed["signature"],
            relayer_private_key=payload.relayer_private_key,
            chain_id=payload.chain_id,
        )

        return {
            "decision": decision,
            "applied": True,
            "deadline": deadline,
            "signature": signed,
            "transaction": tx,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"royalty apply failed: {exc}") from exc


@app.post("/fingerprint/register")
async def register_fingerprint(
    track_id: str = Form(...),
    audio_file: UploadFile = File(...),
) -> dict:
    fp_engine, fp_store = _ensure_fingerprint_engine()
    suffix = Path(audio_file.filename or "sample.wav").suffix or ".wav"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await audio_file.read()
        if not content:
            raise HTTPException(status_code=400, detail="empty audio file")
        tmp.write(content)
        tmp_path = tmp.name

    try:
        fp = fp_engine.extract_fingerprint(tmp_path)
        fp_store.upsert(track_id=track_id, fingerprint=fp)
        return {
            "track_id": track_id,
            "fingerprint_dim": int(fp.shape[0]),
            "status": "registered",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"fingerprint failed: {exc}") from exc
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/fingerprint/check")
async def check_fingerprint(
    audio_file: UploadFile = File(...),
    threshold: float = Form(0.90),
) -> dict:
    fp_engine, fp_store = _ensure_fingerprint_engine()
    if threshold < 0.0 or threshold > 1.0:
        raise HTTPException(status_code=400, detail="threshold must be between 0 and 1")

    suffix = Path(audio_file.filename or "sample.wav").suffix or ".wav"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await audio_file.read()
        if not content:
            raise HTTPException(status_code=400, detail="empty audio file")
        tmp.write(content)
        tmp_path = tmp.name

    try:
        query_fp = fp_engine.extract_fingerprint(tmp_path)
        known = fp_store.all()
        result = fp_engine.find_matches(query_fp, known, threshold=threshold)
        result["threshold"] = threshold
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"fingerprint failed: {exc}") from exc
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/reco/train")
def train_recommendations(payload: TrainRecommendationsRequest) -> dict:
    try:
        dataset = [PurchaseRecord(wallet=p.wallet, token_id=p.token_id) for p in payload.purchases]
        stats = reco_engine.fit(dataset, latent_dim=payload.latent_dim)
        return {
            "status": "trained",
            "source": "json",
            "stats": stats,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"recommendation training failed: {exc}") from exc


@app.post("/reco/train-from-chain")
def train_recommendations_from_chain(payload: TrainFromChainRequest) -> dict:
    try:
        records = fetch_license_purchases_from_chain(
            rpc_url=payload.rpc_url,
            contract_address=payload.contract_address,
            from_block=payload.from_block,
            to_block=payload.to_block,
        )
        stats = reco_engine.fit(records, latent_dim=payload.latent_dim)
        return {
            "status": "trained",
            "source": "onchain-events",
            "stats": stats,
            "fetched_records": len(records),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"onchain training failed: {exc}") from exc


@app.get("/reco/{wallet}")
def get_decentralized_playlist(wallet: str, top_k: int = 10, exclude_owned: bool = True) -> dict:
    try:
        if top_k < 1 or top_k > 100:
            raise ValueError("top_k must be between 1 and 100")
        return reco_engine.recommend(wallet=wallet, top_k=top_k, exclude_owned=exclude_owned)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"recommendation failed: {exc}") from exc


@app.post("/genai/register-voice-model")
def register_voice_model(payload: VoiceModelRegisterRequest) -> dict:
    try:
        generation_price_wei = eth_to_wei_decimal(payload.generation_price_eth)
        tx = register_voice_model_onchain(
            rpc_url=payload.rpc_url,
            contract_address=payload.contract_address,
            model_uri=payload.model_uri,
            generation_price_wei=generation_price_wei,
            owner_share_bps=payload.owner_share_bps,
            private_key=payload.private_key,
            chain_id=payload.chain_id,
        )
        return {
            "generation_price_eth": payload.generation_price_eth,
            "generation_price_wei": generation_price_wei,
            "owner_share_bps": payload.owner_share_bps,
            "transaction": tx,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"voice model register failed: {exc}") from exc


@app.get("/genai/voice-model/{voice_model_id}")
def get_voice_model(voice_model_id: int, rpc_url: str, contract_address: str) -> dict:
    try:
        if voice_model_id < 1:
            raise ValueError("voice_model_id must be >= 1")
        return get_voice_model_onchain(
            rpc_url=rpc_url,
            contract_address=contract_address,
            voice_model_id=voice_model_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"voice model fetch failed: {exc}") from exc


@app.post("/genai/generate-with-rental")
def generate_with_rental(payload: VoiceGenerationRequest) -> dict:
    try:
        model = get_voice_model_onchain(
            rpc_url=payload.rpc_url,
            contract_address=payload.contract_address,
            voice_model_id=payload.voice_model_id,
        )

        if not model["active"]:
            raise ValueError("voice model is not active")

        request_hash = Web3.keccak(
            text=f"{payload.voice_model_id}:{payload.prompt}:{payload.style_hint}:{time.time_ns()}"
        ).hex()

        tx = purchase_voice_generation_onchain(
            rpc_url=payload.rpc_url,
            contract_address=payload.contract_address,
            voice_model_id=payload.voice_model_id,
            request_hash=request_hash,
            amount_wei=int(model["generation_price_wei"]),
            private_key=payload.private_key,
            chain_id=payload.chain_id,
        )

        return {
            "request_hash": request_hash,
            "voice_model": model,
            "transaction": tx,
            "generation": {
                "status": "queued",
                "prompt": payload.prompt,
                "style_hint": payload.style_hint,
                "preview_uri": f"ipfs://pending/{request_hash}",
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"generation purchase failed: {exc}") from exc
