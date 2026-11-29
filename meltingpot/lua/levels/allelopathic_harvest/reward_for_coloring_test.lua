--[[ Copyright 2026 DeepMind Technologies Limited.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
]]

local components = require 'meltingpot.lua.levels.allelopathic_harvest.components'
local test_runner = require 'testing.test_runner'

local tests = {}

local function makeRewarder(cooldown)
  local rewarder = components.RewardForColoring{
      berryIds = {2},
      amount = 3,
      rewardCooldown = cooldown,
  }
  local object = {reward = 0}
  local avatar = {
      addReward = function(self, amount)
        object.reward = object.reward + amount
      end,
  }
  function object:getComponent(name)
    assert(name == 'Avatar')
    return avatar
  end
  rewarder.gameObject = object
  return rewarder, object
end

function tests.zeroCooldownPaysOncePerPlanting()
  local rewarder, object = makeRewarder(0)
  rewarder:rewardIfApplicable(2, 10)
  assert(object.reward == 3, 'First planting paid more than once')
  rewarder:rewardIfApplicable(2, 10)
  assert(object.reward == 6)
end

function tests.newEpisodeClearsPreviousBerryCooldowns()
  local rewarder, object = makeRewarder(128)
  rewarder:rewardIfApplicable(2, 10)
  assert(object.reward == 3)
  -- The simulation calls reset only on components implementing it.
  if rewarder.reset then
    rewarder:reset()
  end
  rewarder:rewardIfApplicable(2, 10)
  assert(object.reward == 6)
end

function tests.positiveCooldownIsIndependentForEachBerry()
  local rewarder, object = makeRewarder(2)
  rewarder:rewardIfApplicable(2, 10)
  rewarder:rewardIfApplicable(2, 10)
  rewarder:rewardIfApplicable(1, 11)
  assert(object.reward == 3)
  rewarder:rewardIfApplicable(2, 11)
  assert(object.reward == 6)
  rewarder:update()
  rewarder:rewardIfApplicable(2, 10)
  assert(object.reward == 6)
  rewarder:update()
  rewarder:rewardIfApplicable(2, 10)
  assert(object.reward == 9)
end

return test_runner.run(tests)
