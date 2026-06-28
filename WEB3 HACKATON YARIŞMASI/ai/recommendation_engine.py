from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from web3 import Web3


_LICENSE_PURCHASED_EVENT_ABI = {
    "anonymous": False,
    "inputs": [
        {"indexed": True, "internalType": "uint256", "name": "tokenId", "type": "uint256"},
        {"indexed": True, "internalType": "address", "name": "buyer", "type": "address"},
        {"indexed": False, "internalType": "uint256", "name": "amountWei", "type": "uint256"},
    ],
    "name": "LicensePurchased",
    "type": "event",
}


@dataclass
class PurchaseRecord:
    wallet: str
    token_id: int


class CollaborativeRecommender:
    def __init__(self) -> None:
        self.wallet_to_idx: Dict[str, int] = {}
        self.track_to_idx: Dict[int, int] = {}
        self.idx_to_wallet: Dict[int, str] = {}
        self.idx_to_track: Dict[int, int] = {}
        self.user_item: csr_matrix | None = None
        self.user_latent: np.ndarray | None = None
        self.item_latent: np.ndarray | None = None
        self.popularity: Dict[int, float] = {}
        self.is_fitted: bool = False

    def fit(self, purchases: List[PurchaseRecord], latent_dim: int = 16) -> Dict[str, Any]:
        if not purchases:
            raise ValueError("no purchase records provided")

        wallets = sorted({p.wallet.lower() for p in purchases})
        tracks = sorted({p.token_id for p in purchases})

        self.wallet_to_idx = {w: i for i, w in enumerate(wallets)}
        self.track_to_idx = {t: i for i, t in enumerate(tracks)}
        self.idx_to_wallet = {i: w for w, i in self.wallet_to_idx.items()}
        self.idx_to_track = {i: t for t, i in self.track_to_idx.items()}

        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []

        interaction_counter: Dict[tuple[int, int], int] = {}
        track_counter: Dict[int, int] = {t: 0 for t in tracks}

        for p in purchases:
            w_idx = self.wallet_to_idx[p.wallet.lower()]
            t_idx = self.track_to_idx[p.token_id]
            key = (w_idx, t_idx)
            interaction_counter[key] = interaction_counter.get(key, 0) + 1
            track_counter[p.token_id] += 1

        for (w_idx, t_idx), cnt in interaction_counter.items():
            rows.append(w_idx)
            cols.append(t_idx)
            vals.append(float(cnt))

        self.user_item = csr_matrix((vals, (rows, cols)), shape=(len(wallets), len(tracks)))

        min_axis = min(self.user_item.shape)
        if min_axis <= 1:
            self.user_latent = np.zeros((self.user_item.shape[0], 1), dtype=np.float32)
            self.item_latent = np.zeros((1, self.user_item.shape[1]), dtype=np.float32)
        else:
            n_components = max(1, min(latent_dim, min_axis - 1))
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            self.user_latent = svd.fit_transform(self.user_item).astype(np.float32)
            self.item_latent = svd.components_.astype(np.float32)

        total = float(sum(track_counter.values()))
        self.popularity = {k: (v / total if total > 0 else 0.0) for k, v in track_counter.items()}
        self.is_fitted = True

        return {
            "wallet_count": len(wallets),
            "track_count": len(tracks),
            "interaction_count": len(interaction_counter),
        }

    def _owned_tracks(self, wallet: str) -> set[int]:
        if self.user_item is None or wallet.lower() not in self.wallet_to_idx:
            return set()
        row_idx = self.wallet_to_idx[wallet.lower()]
        row = self.user_item.getrow(row_idx)
        return {self.idx_to_track[i] for i in row.indices}

    def recommend(self, wallet: str, top_k: int = 10, exclude_owned: bool = True) -> Dict[str, Any]:
        if not self.is_fitted:
            raise ValueError("recommender is not trained")

        wallet_key = wallet.lower()
        owned = self._owned_tracks(wallet_key)

        if wallet_key in self.wallet_to_idx and self.user_latent is not None and self.item_latent is not None:
            w_idx = self.wallet_to_idx[wallet_key]
            scores = self.user_latent[w_idx] @ self.item_latent
            ranked_indices = np.argsort(scores)[::-1]
            ranked_tracks = [self.idx_to_track[int(i)] for i in ranked_indices]
            ranked_scores = [float(scores[int(i)]) for i in ranked_indices]
        else:
            # Cold-start: use global purchase trends across all wallets.
            ranked = sorted(self.popularity.items(), key=lambda x: x[1], reverse=True)
            ranked_tracks = [t for t, _ in ranked]
            ranked_scores = [float(s) for _, s in ranked]

        playlist = []
        for track_id, score in zip(ranked_tracks, ranked_scores):
            if exclude_owned and track_id in owned:
                continue
            playlist.append({"token_id": track_id, "score": round(score, 6)})
            if len(playlist) >= top_k:
                break

        return {
            "wallet": wallet,
            "playlist": playlist,
            "exclude_owned": exclude_owned,
            "wallet_purchase_count": len(owned),
        }


def fetch_license_purchases_from_chain(
    rpc_url: str,
    contract_address: str,
    from_block: int = 0,
    to_block: int | str = "latest",
) -> List[PurchaseRecord]:
    w3 = Web3(Web3.HTTPProvider(rpc_url))
    if not w3.is_connected():
        raise ValueError("rpc connection failed")

    contract = w3.eth.contract(
        address=Web3.to_checksum_address(contract_address),
        abi=[_LICENSE_PURCHASED_EVENT_ABI],
    )

    logs = contract.events.LicensePurchased().get_logs(from_block=from_block, to_block=to_block)

    records: List[PurchaseRecord] = []
    for event in logs:
        args = event["args"]
        records.append(PurchaseRecord(wallet=str(args["buyer"]).lower(), token_id=int(args["tokenId"])))

    return records


reco_engine = CollaborativeRecommender()
