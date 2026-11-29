"""Token-budgeted source slices that retain original Unicode character offsets."""
from __future__ import annotations

from .data import Chunk, Document, chunk_documents
from .progress import Progress


def load_tokenizer(encoder_config: dict):
    if encoder_config["provider"] != "sentence_transformers":
        raise ValueError("Token-aware chunking requires a sentence_transformers encoder")
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError('Install embeddings support: pip install -e ".[embeddings]"') from error
    return AutoTokenizer.from_pretrained(
        encoder_config["model"], revision=encoder_config.get("revision"),
        use_fast=True, trust_remote_code=False,
        **({"cache_dir": encoder_config["cache_folder"]} if encoder_config.get("cache_folder") else {}),
        **({"local_files_only": True} if encoder_config.get("local_files_only") else {}),
    )


def input_length(tokenizer, text: str, prompt: str = "") -> int:
    return len(tokenizer(prompt + text, add_special_tokens=True, truncation=False)["input_ids"])


def token_chunks(documents: list[Document], tokenizer, size: int, overlap: int,
                 prompt: str = "", progress: Progress | None = None) -> list[Chunk]:
    """size includes prompt and special tokens; overlap counts source tokens."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Token-aware chunking requires a fast tokenizer with character offsets")
    budget = size - input_length(tokenizer, "", prompt)
    if budget <= 0 or not 0 <= overlap < budget:
        raise ValueError("Token budget must fit the prompt/special tokens and exceed source-token overlap")
    chunks = []
    for index, doc in enumerate(documents):
        encoded = tokenizer(doc.text, add_special_tokens=False, truncation=False,
                            return_offsets_mapping=True, return_attention_mask=False,
                            verbose=False)
        offsets = encoded["offset_mapping"]
        cursor = 0
        if not offsets:
            if input_length(tokenizer, doc.text, prompt) > size:
                raise ValueError("Document cannot be represented within the token budget")
            chunks.append(Chunk(f"{doc.id}:0:{len(doc.text)}", doc.id, doc.text, 0, len(doc.text)))
        while cursor < len(offsets):
            end_token = min(cursor + budget, len(offsets))
            start = 0 if cursor == 0 else offsets[cursor][0]
            # Retokenizing a source slice can change token boundaries. Verify the
            # actual prompted input, rather than assuming token counts add exactly.
            while end_token > cursor:
                end = len(doc.text) if end_token == len(offsets) else max(offsets[end_token-1][1], offsets[end_token][0])
                text = doc.text[start:end]
                if end > start and input_length(tokenizer, text, prompt) <= size:
                    break
                end_token -= 1
            else:
                raise ValueError("Cannot fit a source token plus prompt into chunking.size_tokens")
            chunks.append(Chunk(f"{doc.id}:{start}:{end}", doc.id, text, start, end))
            if end_token == len(offsets):
                break
            cursor = max(cursor+1, end_token-overlap)
        if progress and ((index+1) % 25 == 0 or index+1 == len(documents)):
            progress.log(f"Token chunking: {index+1}/{len(documents)} documents, {len(chunks)} chunks")
    return chunks


def build_chunks(documents: list[Document], config: dict, encoder_config: dict,
                 progress: Progress | None = None) -> list[Chunk]:
    if config.get("mode", "characters") == "characters":
        return chunk_documents(documents, config["size_chars"], config["overlap_chars"])
    encoder_config = config.get("tokenizer", encoder_config)
    tokenizer = load_tokenizer(encoder_config)
    size = config["size_tokens"]
    limit = encoder_config.get("max_seq_length", tokenizer.model_max_length)
    if size > limit:
        raise ValueError(f"chunking.size_tokens ({size}) exceeds encoder input limit ({limit})")
    return token_chunks(documents, tokenizer, size, config["overlap_tokens"],
                        encoder_config.get("document_prompt", ""), progress)
