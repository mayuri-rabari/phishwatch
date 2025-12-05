import socket
import idna
from urllib.parse import urlparse
from datetime import datetime
import ssl
import OpenSSL
import whois

SUSPICIOUS_TOKENS = [
    "login","secure","bank","verify","update",
    "account","signin","paypal","appleid"
]

def is_ip_host(host):
    try:
        socket.inet_aton(host)
        return 1
    except:
        return 0

def is_punycode(host):
    return 1 if ("xn--" in host) else 0

def path_length(url):
    return len(urlparse(url).path or "")

def num_subdomains(host):
    parts = host.split(".")
    return max(0, len(parts) - 2)

def count_suspicious_tokens(url):
    u = url.lower()
    return sum(1 for t in SUSPICIOUS_TOKENS if t in u)

def has_at_symbol(url):
    return 1 if "@" in url else 0

def age_days_from_whois(domain):
    try:
        w = whois.whois(domain)
        cd = w.creation_date
        if isinstance(cd, list):
            cd = cd[0]
        if not cd:
            return -1
        return (datetime.now() - cd).days
    except:
        return -1

def get_tls_info(host, timeout=5):
    try:
        ctx = ssl.create_default_context()
        conn = ctx.wrap_socket(socket.socket(), server_hostname=host)
        conn.settimeout(timeout)
        conn.connect((host, 443))
        cert_bin = conn.getpeercert(True)
        x509 = OpenSSL.crypto.load_certificate(OpenSSL.crypto.FILETYPE_ASN1, cert_bin)

        issuer = dict(x509.get_issuer().get_components())
        subject = dict(x509.get_subject().get_components())

        expiry = datetime.strptime(x509.get_notAfter().decode(), "%Y%m%d%H%M%SZ")

        return {
            "issuer": issuer.get(b"O", b"").decode(),
            "subject_cn": subject.get(b"CN", b"").decode(),
            "not_after_days": (expiry - datetime.now()).days
        }
    except:
        return {"issuer": "", "subject_cn": "", "not_after_days": -999}

def extract_features(url):
    parsed = urlparse(url if "://" in url else "http://" + url)
    host = parsed.netloc.split(":")[0]

    try:
        decoded = idna.decode(host)
    except:
        decoded = host

    feats = {
        "is_ip": is_ip_host(decoded),
        "is_punycode": is_punycode(decoded),
        "path_len": path_length(url),
        "subdomains": num_subdomains(decoded),
        "suspicious_tokens": count_suspicious_tokens(url),
        "has_at": has_at_symbol(url),
        "whois_age_days": age_days_from_whois(decoded)
    }

    tls = get_tls_info(decoded)
    feats.update({"tls_not_after_days": tls.get("not_after_days", -999)})

    return feats
