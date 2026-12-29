import dspy


class ClassifySeverity(dspy.Signature):
    """Classify an incident alert into P1, P2, P3, or P4 severity."""

    alert_text: str = dspy.InputField(desc="Raw monitoring alert message.")
    severity: str = dspy.OutputField(desc="One of: P1, P2, P3, P4.")


class ExtractService(dspy.Signature):
    """Identify the affected service slug in lowercase kebab-case."""

    alert_text: str = dspy.InputField(desc="Raw monitoring alert message.")
    severity: str = dspy.InputField(desc="Severity assigned in the previous step.")
    service: str = dspy.OutputField(desc="Affected service name in lowercase kebab-case.")


class IncidentTriagePipeline(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classify_severity = dspy.Predict(ClassifySeverity)
        self.extract_service = dspy.Predict(ExtractService)

    def forward(self, alert_text: str) -> dspy.Prediction:
        severity_result = self.classify_severity(alert_text=alert_text)
        service_result = self.extract_service(alert_text=alert_text, severity=severity_result.severity)
        return dspy.Prediction(
            severity=severity_result.severity,
            service=service_result.service,
        )
