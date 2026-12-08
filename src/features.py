import re
from urllib.parse import urlsplit

# URL EXTRACTION

def extract_urls(email):
    pattern = r'https?://[^\s<>"\']+|www\.[^\s<>"\']+'

    urls = re.findall(
        pattern,
        email,
        flags=re.IGNORECASE
    )

    return[
        url.rstrip(".,;:!?)]}")
        for url in urls
    ]

# URL SECURITY ANALYSIS

def analyze_url(url):
    result ={
        "url":url,
        "flags": [],
        "suspicious": False
    }

    normalized_url = url

    if url.lower().startswith("www. "):
        normalized_url = "http://" + url

    try:
        parsed = urlsplit(normalized_url)
        hostname = parsed.hostname or ""
        hostname= hostname.lower()

        if not hostname:
            result["flags"].append("Invalid or missing hostname")

        if parsed.scheme == "http":
            result["flags"].append(
                "Uses unencrypted HTTP"
            )

        ipv4_pattern =(
            r"^(?:\d{1,3}\.){3}\d{1,3}$"
        )

        if re.match(ipv4_pattern, hostname):
            result["flags"].append(
                "Uses an IP address instead of a domain name"
            )

        shorteners =[
            "bit.ly",
            "tinyurl.com",
            "t.co",
            "is.gd",
            "cutt.ly",
            "rb.gy"
        ]

        if hostname in shorteners:
            result["flags"].append(
                "Uses a URL shortening service"
            )

        if "@" in parsed.netloc:
            result["flags"].append(
                "Contains user-information syntax in URL"
            )

        if "xn--" in hostname:
            result["flags"].append(
                "Contain a punycode domain"
            )

        if len(url) > 100:
            result["flags"].append(
                "Unusually long URL"
            )

        if len(hostname.split(".")) > 4:
            result["flags"].append(
                "Contain many domain levels"
            )

        result["suspicious"] = len(result["flags"]) >0

    except ValueError:
        result["flags"].append("URL parsing failed")
        result["suspicious"] = True

    return result

# EMAIL KEYWORD ANALYSIS

def analyze_keywords(email):

    categories = {
        "Urgency" : [
            "urgent",
            "immediately",
            "act now",
            "limited time",
            "expires today"
        ],

        "Account Security": [
            "verify your account",
            "account suspended",
            "reset your password",
            "confirm your identity",
            "unusual login"
        ],

        "Financial":[
            "bank details",
            "credit card",
            "payment required",
            "refund",
            "wire transfer"
        ],

        "Prize and Rewards":[
            "you won",
            "free prize",
            "claim your reward",
            "congratulations"
        ]
    }

    text = email.lower()

    detected ={}

    for category, words in categories.items():
        matches =[
            word for word in words
            if word in text
        ]

        if matches:
            detected[category] = matches

    return detected

# COMPLETE SECURITY ANALYSIS

def analyze_email_security(email):
    urls = extract_urls(email)

    url_result =[
        analyze_url(url)
        for url in urls
    ]

    keyword_results = analyze_keywords(email)

    suspicious_urls = sum(
        result["suspicious"]
        for result in url_result
    )

    total_flags = sum(
        len(result["flags"])
        for result in url_result
    )

    return{
        "total_urls":len(urls),
        "suspicious_urls": suspicious_urls,
        "url_result": url_result,
        "keyword_results": keyword_results,
        "total_url_flags": total_flags
    }