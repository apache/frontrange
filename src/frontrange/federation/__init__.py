# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Offline, local-process federated training primitives."""

from .config import FederationConfig, ParticipantConfig, default_federation_config
from .bundles import RoundBundle, UpdateBundle, load_round_bundle, load_update_bundle, write_round_bundle, write_update_bundle
from .aggregate import aggregate_updates
from .coordinator import FederationCoordinator

__all__ = [
    "FederationConfig",
    "ParticipantConfig",
    "default_federation_config",
    "RoundBundle",
    "UpdateBundle",
    "load_round_bundle",
    "load_update_bundle",
    "write_round_bundle",
    "write_update_bundle",
    "aggregate_updates",
    "FederationCoordinator",
]
