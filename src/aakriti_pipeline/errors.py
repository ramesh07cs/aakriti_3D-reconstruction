"""Error hierarchy; every infrastructure failure derives from PipelineError."""


class PipelineError(Exception):
    pass


class ConfigError(PipelineError):
    pass


class PathSafetyError(PipelineError):
    pass


class ProtectedPathError(PathSafetyError):
    pass


class IntegrityError(PipelineError):
    pass


class CrossObjectError(IntegrityError):
    pass


class UpstreamError(PipelineError):
    pass


class StateError(PipelineError):
    pass


class TransitionError(StateError):
    pass


class ApprovalError(StateError):
    pass


class LockError(PipelineError):
    pass
