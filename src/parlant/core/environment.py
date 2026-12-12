# Copyright 2026 Emcie Co Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The environment a Parlant server runs in.

Set with ``PARLANT_ENV``. The environment decides how the server configures
itself — most visibly its authorization policy — and is recorded on every
session it creates, so observability can tell real traffic apart from a
developer poking at their agent.
"""

from enum import Enum
import os

ENVIRONMENT_ENV_VAR = "PARLANT_ENV"


class Environment(Enum):
    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


def resolve_environment(value: str | None = None) -> Environment:
    """The configured environment, defaulting to development when unset.

    An explicitly configured but unrecognized value is rejected: development
    mode relaxes protections (allow-all authorization), so it must be chosen
    deliberately, never fallen into by a typo such as ``prod``.
    """
    raw = (value if value is not None else os.environ.get(ENVIRONMENT_ENV_VAR, "")).strip().lower()

    if not raw:
        return Environment.DEVELOPMENT

    try:
        return Environment(raw)
    except ValueError:
        valid = ", ".join(environment.value for environment in Environment)
        raise ValueError(
            f"Invalid {ENVIRONMENT_ENV_VAR}={raw!r}; expected one of: {valid}. "
            "Refusing to fall back to development mode, which relaxes protections."
        ) from None
