"""In-process execution straight through the tool registry."""


class LocalExecutor:
    def __init__(self, registry):
        self.registry = registry

    def execute(self, name, inputs, *, task_dir, trace, state, attempt=None):
        return self.registry.dispatch(name, inputs, task_dir=task_dir,
                                      trace=trace, state=state)
