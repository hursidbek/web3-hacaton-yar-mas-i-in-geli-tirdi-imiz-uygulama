from __future__ import annotations

import os
from typing import Any, Dict

from eth_account import Account
from eth_account.messages import encode_defunct
from web3 import Web3


_VALIDATION_ABI = [
    {
        "inputs": [
            {"internalType": "uint256", "name": "tokenId", "type": "uint256"},
            {"internalType": "bool", "name": "approved", "type": "bool"},
            {"internalType": "uint256", "name": "deadline", "type": "uint256"},
            {"internalType": "bytes", "name": "signature", "type": "bytes"},
        ],
        "name": "validateTrackByOracle",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    }
]

_ROYALTY_UPDATE_ABI = [
    {
        "inputs": [
            {"internalType": "uint256", "name": "tokenId", "type": "uint256"},
            {"internalType": "uint96", "name": "newCreatorBps", "type": "uint96"},
            {"internalType": "uint256", "name": "deadline", "type": "uint256"},
            {"internalType": "bytes", "name": "signature", "type": "bytes"},
        ],
        "name": "updateRoyaltyPercentage",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    }
]


def build_validation_digest(
    contract_address: str,
    chain_id: int,
    token_id: int,
    approved: bool,
    deadline: int,
) -> bytes:
    return Web3.solidity_keccak(
        ["address", "uint256", "uint256", "bool", "uint256"],
        [Web3.to_checksum_address(contract_address), chain_id, token_id, approved, deadline],
    )


def sign_ai_validation(
    contract_address: str,
    chain_id: int,
    token_id: int,
    approved: bool,
    deadline: int,
    private_key: str | None = None,
) -> Dict[str, Any]:
    pk = private_key or os.getenv("SOUNDBLOCK_AI_ORACLE_PRIVATE_KEY")
    if not pk:
        raise ValueError("missing oracle private key")

    digest = build_validation_digest(
        contract_address=contract_address,
        chain_id=chain_id,
        token_id=token_id,
        approved=approved,
        deadline=deadline,
    )

    msg = encode_defunct(primitive=digest)
    signed = Account.sign_message(msg, private_key=pk)
    signer = Account.from_key(pk)

    return {
        "digest": Web3.to_hex(digest),
        "signature": signed.signature.hex(),
        "oracle_signer": signer.address,
        "token_id": token_id,
        "approved": approved,
        "deadline": deadline,
    }


def submit_validation_onchain(
    rpc_url: str,
    contract_address: str,
    token_id: int,
    approved: bool,
    deadline: int,
    signature: str,
    relayer_private_key: str | None = None,
    chain_id: int | None = None,
) -> Dict[str, Any]:
    pk = relayer_private_key or os.getenv("SOUNDBLOCK_RELAYER_PRIVATE_KEY")
    if not pk:
        raise ValueError("missing relayer private key")

    w3 = Web3(Web3.HTTPProvider(rpc_url))
    if not w3.is_connected():
        raise ValueError("rpc connection failed")

    sender = w3.eth.account.from_key(pk)
    contract = w3.eth.contract(address=Web3.to_checksum_address(contract_address), abi=_VALIDATION_ABI)

    resolved_chain_id = chain_id if chain_id is not None else w3.eth.chain_id
    nonce = w3.eth.get_transaction_count(sender.address)

    tx = contract.functions.validateTrackByOracle(token_id, approved, deadline, bytes.fromhex(signature.removeprefix("0x"))).build_transaction(
        {
            "from": sender.address,
            "nonce": nonce,
            "chainId": resolved_chain_id,
            "gas": 250_000,
        }
    )

    latest = w3.eth.get_block("latest")
    base_fee = latest.get("baseFeePerGas", w3.to_wei(1, "gwei"))
    tx["maxPriorityFeePerGas"] = w3.to_wei(1.5, "gwei")
    tx["maxFeePerGas"] = int(base_fee * 2 + tx["maxPriorityFeePerGas"])

    signed = sender.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)

    return {
        "tx_hash": tx_hash.hex(),
        "status": int(receipt.status),
        "block_number": int(receipt.blockNumber),
        "submitted_by": sender.address,
    }


def build_royalty_update_digest(
    contract_address: str,
    chain_id: int,
    token_id: int,
    new_creator_bps: int,
    deadline: int,
) -> bytes:
    return Web3.solidity_keccak(
        ["address", "uint256", "uint256", "uint96", "uint256"],
        [Web3.to_checksum_address(contract_address), chain_id, token_id, new_creator_bps, deadline],
    )


def sign_dynamic_royalty_update(
    contract_address: str,
    chain_id: int,
    token_id: int,
    new_creator_bps: int,
    deadline: int,
    private_key: str | None = None,
) -> Dict[str, Any]:
    pk = private_key or os.getenv("SOUNDBLOCK_AI_ORACLE_PRIVATE_KEY")
    if not pk:
        raise ValueError("missing oracle private key")

    digest = build_royalty_update_digest(
        contract_address=contract_address,
        chain_id=chain_id,
        token_id=token_id,
        new_creator_bps=new_creator_bps,
        deadline=deadline,
    )

    msg = encode_defunct(primitive=digest)
    signed = Account.sign_message(msg, private_key=pk)
    signer = Account.from_key(pk)

    return {
        "digest": Web3.to_hex(digest),
        "signature": signed.signature.hex(),
        "oracle_signer": signer.address,
        "token_id": token_id,
        "new_creator_bps": int(new_creator_bps),
        "deadline": deadline,
    }


def submit_royalty_update_onchain(
    rpc_url: str,
    contract_address: str,
    token_id: int,
    new_creator_bps: int,
    deadline: int,
    signature: str,
    relayer_private_key: str | None = None,
    chain_id: int | None = None,
) -> Dict[str, Any]:
    pk = relayer_private_key or os.getenv("SOUNDBLOCK_RELAYER_PRIVATE_KEY")
    if not pk:
        raise ValueError("missing relayer private key")

    w3 = Web3(Web3.HTTPProvider(rpc_url))
    if not w3.is_connected():
        raise ValueError("rpc connection failed")

    sender = w3.eth.account.from_key(pk)
    contract = w3.eth.contract(address=Web3.to_checksum_address(contract_address), abi=_ROYALTY_UPDATE_ABI)

    resolved_chain_id = chain_id if chain_id is not None else w3.eth.chain_id
    nonce = w3.eth.get_transaction_count(sender.address)

    tx = contract.functions.updateRoyaltyPercentage(
        token_id,
        new_creator_bps,
        deadline,
        bytes.fromhex(signature.removeprefix("0x")),
    ).build_transaction(
        {
            "from": sender.address,
            "nonce": nonce,
            "chainId": resolved_chain_id,
            "gas": 250_000,
        }
    )

    latest = w3.eth.get_block("latest")
    base_fee = latest.get("baseFeePerGas", w3.to_wei(1, "gwei"))
    tx["maxPriorityFeePerGas"] = w3.to_wei(1.5, "gwei")
    tx["maxFeePerGas"] = int(base_fee * 2 + tx["maxPriorityFeePerGas"])

    signed = sender.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)

    return {
        "tx_hash": tx_hash.hex(),
        "status": int(receipt.status),
        "block_number": int(receipt.blockNumber),
        "submitted_by": sender.address,
    }
