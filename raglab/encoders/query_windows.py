"""Optional explicit long-query pooling for case-to-case retrieval."""
import math
from ..chunking import token_chunks
from ..datasets.schema import Document


def encode_query(encoder, text, config):
    policy=config.get('query_chunking')
    if not policy:return encoder.encode_queries([text])[0]
    if not hasattr(encoder,'model') or not hasattr(encoder.model,'tokenizer'):
        raise ValueError('Query token windows require a Sentence Transformers tokenizer')
    chunks=token_chunks([Document('query',text)],encoder.model.tokenizer,policy['size_tokens'],policy['overlap_tokens'],config.get('query_prompt',''))
    vectors=encoder.encode_queries([c.text for c in chunks])
    dimension=len(vectors[0]);result=[sum(v[i] for v in vectors)/len(vectors) for i in range(dimension)]
    norm=math.sqrt(sum(x*x for x in result)) or 1.
    return [x/norm for x in result]
