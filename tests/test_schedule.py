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

import pytest

from frontrange.train import TokenBudgetSchedule

pytestmark = pytest.mark.unit


def test_shifted_token_schedule():
    schedule = TokenBudgetSchedule(context_length=32, effective_batch_size=4, token_budget=744)
    assert schedule.tokens_per_sequence == 31
    assert schedule.tokens_per_update == 124
    assert schedule.updates == 6
    assert schedule.accounted_tokens == 744
