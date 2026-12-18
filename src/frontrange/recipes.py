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

"""Named recipe constants for callers that prefer module-level access."""
from .config import get_recipe

TINY = get_recipe("tiny")
PRODUCTION_300M_A100 = get_recipe("300m-a100")
PRODUCTION = PRODUCTION_300M_A100
SMALL_40M_TITANX = get_recipe("40m-titanx")
MEDIUM_110M_TITANX = get_recipe("110m-titanx")
SMALL_22M_GTX1060 = get_recipe("22m-gtx1060")
COGNITIVE_CORE = get_recipe("cognitive-core")
COGNITIVE_CORE_TITANX = get_recipe("cognitive-core-titanx")
TINY_RECIPE = TINY
PRODUCTION_RECIPE = PRODUCTION_300M_A100
RECIPES = {
    "tiny": TINY,
    "300m-a100": PRODUCTION_300M_A100,
    "40m-titanx": SMALL_40M_TITANX,
    "110m-titanx": MEDIUM_110M_TITANX,
    "22m-gtx1060": SMALL_22M_GTX1060,
    "cognitive-core": COGNITIVE_CORE,
    "cognitive-core-titanx": COGNITIVE_CORE_TITANX,
}

__all__ = [
    "COGNITIVE_CORE",
    "COGNITIVE_CORE_TITANX",
    "MEDIUM_110M_TITANX",
    "PRODUCTION",
    "PRODUCTION_300M_A100",
    "PRODUCTION_RECIPE",
    "RECIPES",
    "SMALL_22M_GTX1060",
    "SMALL_40M_TITANX",
    "TINY",
    "TINY_RECIPE",
]
