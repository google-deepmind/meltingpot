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

local function makePlayer(color, targets, amounts)
  local object = {reward = 0}
  local avatar = {
      addReward = function(self, amount)
        object.reward = object.reward + amount
      end,
  }
  local rewarder
  if targets then
    rewarder = components.RewardForZapping{
        targetColors = targets,
        amounts = amounts,
    }
    rewarder.gameObject = object
  end
  local named = {
      Avatar = avatar,
      ColorZapper = {colorId = color},
      RewardForZapping = rewarder,
  }
  function object:getComponent(name)
    return assert(named[name], 'Missing component: ' .. name)
  end
  function object:hasComponent(name)
    return named[name] ~= nil
  end
  return object, rewarder
end

function tests.rewardUsesHitterAmountsRatherThanVictimAmounts()
  local hitter = makePlayer(1, {2}, {0, 7})
  local victim, receiver = makePlayer(2, {1}, {3, -4})
  receiver:onHit(hitter, 'zapHit')
  assert(hitter.reward == 7, 'Expected hitter reward 7, got ' .. hitter.reward)
  assert(victim.reward == 0)
end

function tests.hitterWithoutOptionalRewardComponentIsIgnored()
  local hitter = makePlayer(1)
  local _, receiver = makePlayer(2, {1}, {3, 4})
  receiver:onHit(hitter, 'zapHit')
  assert(hitter.reward == 0)
end

function tests.nonTargetColorsAndOtherBeamsAreIgnored()
  local hitter = makePlayer(1, {1}, {5, 7})
  local _, receiver = makePlayer(2, {1}, {3, 4})
  receiver:onHit(hitter, 'zapHit')
  receiver:onHit(hitter, 'fire_1')
  assert(hitter.reward == 0)
end

function tests.negativeRewardUsesHitterConfiguration()
  local hitter = makePlayer(1, {2}, {0, -2})
  local _, receiver = makePlayer(2, {1}, {1, 9})
  receiver:onHit(hitter, 'zapHit')
  assert(hitter.reward == -2)
end

return test_runner.run(tests)
