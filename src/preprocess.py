import re

def clean_text(text: str) -> str:
    text = re.sub(
        r'^(From|Subject|Organization|Lines|Distribution|Reply-To|NNTP-Posting-Host):.*$',
        '',
        text,
        flags=re.MULTILINE
    )
    text = re.sub(r'\S+@\S+|http\S+|www\.\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).lower().strip()
    return text