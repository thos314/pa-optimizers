import os
import warnings


_HF_ORIGIN = "https://huggingface.co"
_CONFIGURED_ENDPOINT = None
_CONFIGURED_VERBOSE = False


def _debug_enabled(verbose):
    return bool(verbose or os.environ.get("HF_DEBUG") == "1")


def _rewrite_hf_url(url, endpoint):
    if isinstance(url, str) and url.startswith(_HF_ORIGIN):
        return endpoint + url[len(_HF_ORIGIN) :]
    return url


def _update_hub_constants(endpoint):
    try:
        import huggingface_hub.constants as hf_constants
    except Exception as exc:
        warnings.warn(
            f"Could not import huggingface_hub.constants while configuring HF mirror: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    template = getattr(hf_constants, "HUGGINGFACE_CO_URL_TEMPLATE", None)
    if isinstance(template, str) and template.startswith(_HF_ORIGIN):
        template = endpoint + template[len(_HF_ORIGIN) :]
    else:
        template = endpoint + "/{repo_id}/resolve/{revision}/{filename}"

    for name, value in (
        ("ENDPOINT", endpoint),
        ("HUGGINGFACE_CO_URL_HOME", endpoint),
        ("HUGGINGFACE_CO_URL_TEMPLATE", template),
    ):
        if hasattr(hf_constants, name):
            try:
                setattr(hf_constants, name, value)
            except Exception as exc:
                warnings.warn(
                    f"Could not update huggingface_hub.constants.{name}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )


def _configure_requests_backend(huggingface_hub, endpoint, verbose):
    import requests

    class HFMirrorSession(requests.Session):
        def request(self, method, url, *args, **kwargs):
            new_url = _rewrite_hf_url(url, endpoint)
            if new_url is not url and _debug_enabled(verbose):
                print(f"[rewrite] {url} -> {new_url}")
            return super().request(method, new_url, *args, **kwargs)

    def backend_factory():
        session = HFMirrorSession()
        session.trust_env = True
        return session

    huggingface_hub.configure_http_backend(backend_factory=backend_factory)


def _configure_httpx_backend(huggingface_hub, endpoint, verbose):
    try:
        import httpx
    except Exception as exc:
        warnings.warn(
            "huggingface_hub exposes set_client_factory, but httpx is not available; "
            f"HF URL rewrite backend was not installed: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return False

    class HFMirrorClient(httpx.Client):
        def request(self, method, url, *args, **kwargs):
            url_text = str(url)
            new_url = _rewrite_hf_url(url_text, endpoint)
            if new_url != url_text and _debug_enabled(verbose):
                print(f"[rewrite] {url_text} -> {new_url}")
            return super().request(method, new_url, *args, **kwargs)

    def client_factory():
        return HFMirrorClient(trust_env=True)

    huggingface_hub.set_client_factory(client_factory)
    return True


def configure_hf_mirror(endpoint: str | None = None, verbose: bool = False) -> str | None:
    """Configure Hugging Face clients to use hf-mirror, including paginated URLs."""
    global _CONFIGURED_ENDPOINT, _CONFIGURED_VERBOSE

    endpoint = (
        endpoint
        or os.environ.get("HF_ENDPOINT")
        or "https://hf-mirror.com"
    ).rstrip("/")
    if not endpoint:
        return None

    os.environ["HF_ENDPOINT"] = endpoint
    os.environ["HUGGINGFACE_HUB_BASE_URL"] = endpoint
    _update_hub_constants(endpoint)

    try:
        import datasets.config as datasets_config

        if hasattr(datasets_config, "HF_ENDPOINT"):
            datasets_config.HF_ENDPOINT = endpoint
    except Exception:
        pass

    needs_backend_refresh = (
        _CONFIGURED_ENDPOINT != endpoint
        or (_debug_enabled(verbose) and not _debug_enabled(_CONFIGURED_VERBOSE))
    )
    if not needs_backend_refresh:
        return endpoint

    try:
        import huggingface_hub
    except Exception as exc:
        warnings.warn(
            f"Could not import huggingface_hub; HF mirror HTTP rewrite was not installed: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        _CONFIGURED_ENDPOINT = endpoint
        _CONFIGURED_VERBOSE = bool(verbose)
        return endpoint

    backend_configured = False
    if hasattr(huggingface_hub, "configure_http_backend"):
        try:
            _configure_requests_backend(huggingface_hub, endpoint, verbose)
            backend_configured = True
        except Exception as exc:
            warnings.warn(
                f"Could not configure requests-based Hugging Face HTTP backend: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
    elif hasattr(huggingface_hub, "set_client_factory"):
        backend_configured = _configure_httpx_backend(huggingface_hub, endpoint, verbose)

    if not backend_configured:
        warnings.warn(
            "This huggingface_hub version does not expose configure_http_backend "
            "or a compatible set_client_factory; paginated URLs returned as "
            "https://huggingface.co/... may not be rewritten to the mirror.",
            RuntimeWarning,
            stacklevel=2,
        )

    _CONFIGURED_ENDPOINT = endpoint
    _CONFIGURED_VERBOSE = bool(verbose)
    return endpoint
