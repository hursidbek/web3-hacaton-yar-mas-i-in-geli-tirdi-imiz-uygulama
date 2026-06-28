from __future__ import annotations

import os
from decimal import Decimal, InvalidOperation
from typing import Any, Dict

from web3 import Web3


_MINIMAL_ABI = [
    {
        "inputs": [
            {"internalType": "string", "name": "modelUri", "type": "string"},
            {"internalType": "uint256", "name": "generationPriceWei", "type": "uint256"},
            {"internalType": "uint96", "name": "ownerShareBps", "type": "uint96"},
        ],
        "name": "registerVoiceModel",
        "outputs": [{"internalType": "uint256", "name": "voiceModelId", "type": "uint256"}],
        "stateMutability": "nonpayable",
        "type": "function",
    },
    {
        "inputs": [
            {"internalType": "uint256", "name": "voiceModelId", "type": "uint256"},
            {"internalType": "bytes32", "name": "requestHash", "type": "bytes32"},
        ],
        "name": "purchaseVoiceGeneration",
        "outputs": [],
        "stateMutability": "payable",
        "type": "function",
    },
    {
        "inputs": [{"internalType": "uint256", "name": "", "type": "uint256"}],
        "name": "voiceModels",
        "outputs": [
            {"internalType": "address", "name": "owner", "type": "address"},
            {"internalType": "string", "name": "modelUri", "type": "string"},
            {"internalType": "uint256", "name": "generationPriceWei", "type": "uint256"},
            {"internalType": "uint96", "name": "ownerShareBps", "type": "uint96"},
            {"internalType": "bool", "name": "active", "type": "bool"},
        ],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [
            {"internalType": "uint256", "name": "tokenId", "type": "uint256"},
            {"internalType": "uint256", "name": "newPriceWei", "type": "uint256"},
        ],
        "name": "setLicensePrice",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    }
]


def eth_to_wei_decimal(value_eth: float) -> int:
    try:
        value = Decimal(str(value_eth))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("invalid eth value") from exc

    if value <= 0:
        raise ValueError("eth value must be positive")

    wei = int(value * Decimal(10**18))
    if wei <= 0:
        raise ValueError("wei value must be positive")

    return wei


def update_license_price_onchain(
    rpc_url: str,
    contract_address: str,
    token_id: int,
    new_price_wei: int,
    private_key: str | None = None,
    chain_id: int | None = None,
) -> Dict[str, Any]:
    pk = private_key or os.getenv("SOUNDBLOCK_PRIVATE_KEY")
    if not pk:
        raise ValueError("missing private key; provide it or set SOUNDBLOCK_PRIVATE_KEY")

    w3 = Web3(Web3.HTTPProvider(rpc_url))
    if not w3.is_connected():
        raise ValueError("rpc connection failed")

    account = w3.eth.account.from_key(pk)
    contract = w3.eth.contract(address=Web3.to_checksum_address(contract_address), abi=_MINIMAL_ABI)

    resolved_chain_id = chain_id if chain_id is not None else w3.eth.chain_id
    nonce = w3.eth.get_transaction_count(account.address)

    tx = contract.functions.setLicensePrice(token_id, new_price_wei).build_transaction(
        {
            "from": account.address,
            "nonce": nonce,
            "chainId": resolved_chain_id,
        }
    )

    if "gas" not in tx:
        tx["gas"] = 220_000

    if "maxFeePerGas" not in tx or "maxPriorityFeePerGas" not in tx:
        latest = w3.eth.get_block("latest")
        base_fee = latest.get("baseFeePerGas", w3.to_wei(1, "gwei"))
        tx["maxPriorityFeePerGas"] = w3.to_wei(1.5, "gwei")
        tx["maxFeePerGas"] = int(base_fee * 2 + tx["maxPriorityFeePerGas"])

    signed = account.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)

    return {
        "tx_hash": tx_hash.hex(),
        "status": int(receipt.status),
        "block_number": int(receipt.blockNumber),
        "from": account.address,
        "token_id": token_id,
        "new_price_wei": new_price_wei,
    }


def register_voice_model_onchain(
    rpc_url: str,
    contract_address: str,
    model_uri: str,
    generation_price_wei: int,
    owner_share_bps: int,
    private_key: str | None = None,
    chain_id: int | None = None,
) -> Dict[str, Any]:
    pk = private_key or os.getenv("SOUNDBLOCK_PRIVATE_KEY")
    if not pk:
        raise ValueError("missing private key; provide it or set SOUNDBLOCK_PRIVATE_KEY")

    if generation_price_wei <= 0:
        raise ValueError("generation_price_wei must be positive")

    if owner_share_bps <= 0 or owner_share_bps > 10_000:
        raise ValueError("owner_share_bps must be between 1 and 10000")

    w3 = Web3(Web3.HTTPProvider(rpc_url))
    if not w3.is_connected():
        raise ValueError("rpc connection failed")

    account = w3.eth.account.from_key(pk)
    contract = w3.eth.contract(address=Web3.to_checksum_address(contract_address), abi=_MINIMAL_ABI)

    resolved_chain_id = chain_id if chain_id is not None else w3.eth.chain_id
    nonce = w3.eth.get_transaction_count(account.address)

    tx = contract.functions.registerVoiceModel(model_uri, generation_price_wei, owner_share_bps).build_transaction(
        {
            "from": account.address,
            "nonce": nonce,
            "chainId": resolved_chain_id,
            "gas": 300_000,
        }
    )

    latest = w3.eth.get_block("latest")
    base_fee = latest.get("baseFeePerGas", w3.to_wei(1, "gwei"))
    tx["maxPriorityFeePerGas"] = w3.to_wei(1.5, "gwei")
    tx["maxFeePerGas"] = int(base_fee * 2 + tx["maxPriorityFeePerGas"])

    signed = account.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)

    return {
        "tx_hash": tx_hash.hex(),
        "status": int(receipt.status),
        "block_number": int(receipt.blockNumber),
        "from": account.address,
    }


def get_voice_model_onchain(
    rpc_url: str,
    contract_address: str,
    voice_model_id: int,
) -> Dict[str, Any]:
    w3 = Web3(Web3.HTTPProvider(rpc_url))
    if not w3.is_connected():
        raise ValueError("rpc connection failed")

    contract = w3.eth.contract(address=Web3.to_checksum_address(contract_address), abi=_MINIMAL_ABI)
    owner, model_uri, generation_price_wei, owner_share_bps, active = contract.functions.voiceModels(voice_model_id).call()

    return {
        "voice_model_id": voice_model_id,
        "owner": owner,
        "model_uri": model_uri,
        "generation_price_wei": int(generation_price_wei),
        "owner_share_bps": int(owner_share_bps),
        "active": bool(active),
    }


def purchase_voice_generation_onchain(
    rpc_url: str,
    contract_address: str,
    voice_model_id: int,
    request_hash: str,
    amount_wei: int,
    private_key: str | None = None,
    chain_id: int | None = None,
) -> Dict[str, Any]:
    pk = private_key or os.getenv("SOUNDBLOCK_PRIVATE_KEY")
    if not pk:
        raise ValueError("missing private key; provide it or set SOUNDBLOCK_PRIVATE_KEY")

    if amount_wei <= 0:
        raise ValueError("amount_wei must be positive")

    w3 = Web3(Web3.HTTPProvider(rpc_url))
    if not w3.is_connected():
        raise ValueError("rpc connection failed")

    account = w3.eth.account.from_key(pk)
    contract = w3.eth.contract(address=Web3.to_checksum_address(contract_address), abi=_MINIMAL_ABI)

    request_hash_bytes = bytes.fromhex(request_hash.removeprefix("0x"))
    if len(request_hash_bytes) != 32:
        raise ValueError("request_hash must be 32-byte hex")

    resolved_chain_id = chain_id if chain_id is not None else w3.eth.chain_id
    nonce = w3.eth.get_transaction_count(account.address)

    tx = contract.functions.purchaseVoiceGeneration(voice_model_id, request_hash_bytes).build_transaction(
        {
            "from": account.address,
            "nonce": nonce,
            "chainId": resolved_chain_id,
            "value": amount_wei,
            "gas": 260_000,
        }
    )

    latest = w3.eth.get_block("latest")
    base_fee = latest.get("baseFeePerGas", w3.to_wei(1, "gwei"))
    tx["maxPriorityFeePerGas"] = w3.to_wei(1.5, "gwei")
    tx["maxFeePerGas"] = int(base_fee * 2 + tx["maxPriorityFeePerGas"])

    signed = account.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)

    return {
        "tx_hash": tx_hash.hex(),
        "status": int(receipt.status),
        "block_number": int(receipt.blockNumber),
        "from": account.address,
        "voice_model_id": voice_model_id,
        "request_hash": request_hash,
        "amount_wei": amount_wei,
    }
