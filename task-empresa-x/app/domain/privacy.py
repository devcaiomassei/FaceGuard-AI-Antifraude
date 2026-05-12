import hashlib
import hmac
from dataclasses import dataclass

from app.domain.models import ConsentRecord


class PrivacyViolation(ValueError):
    pass


@dataclass(frozen=True)
class PrivacyGuard:
    secret: str = "local-development-secret"

    def require_consent(self, consent: ConsentRecord) -> None:
        if not consent.accepted:
            raise PrivacyViolation("Consentimento biometrico obrigatorio para processar a validacao.")
        if not consent.data_subject_id:
            raise PrivacyViolation("Titular de dados ausente.")
        if not consent.purpose:
            raise PrivacyViolation("Finalidade de tratamento ausente.")

    def pseudonymize(self, value: str) -> str:
        digest = hmac.new(self.secret.encode(), value.encode(), hashlib.sha256).hexdigest()
        return f"sub_{digest[:32]}"

    def sha256(self, payload: bytes) -> str:
        return hashlib.sha256(payload).hexdigest()
