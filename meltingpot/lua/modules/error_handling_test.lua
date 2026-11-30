--[[ Copyright 2020 DeepMind Technologies Limited.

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

-- Tests for the `error_handling` module.
local meltingpot = 'meltingpot.lua.modules.'
local error_handling = require(meltingpot .. 'error_handling')

local strings = require 'common.strings'
local asserts = require 'testing.asserts'
local test_runner = require 'testing.test_runner'


local tests = {}

local function _makeError(badFn, handler)
  -- Causes an error and returns the trace (up to this point in the stack.)
  local current_trace = handler('')
  local status, trace = xpcall(function() badFn() end, handler)
  -- Remove info for frames above the current one.
  local ct = #current_trace
  local t = #trace
  while current_trace:sub(ct, ct) == trace:sub(t, t) and t > 0 and ct > 0 do
    ct = ct - 1
    t = t - 1
  end
  return status, trace:sub(1, t)
end

function tests.noAttachedInfoMatchesOriginalTrace()
  local badFn = function() error('cool error') end

  error_handling.useCustomTraceback(false)
  local status_original, error_original = _makeError(badFn, debug.traceback)
  asserts.EQ(status_original, false)

  error_handling.useCustomTraceback(true)
  local status_custom, error_custom = _makeError(badFn, debug.traceback)
  asserts.EQ(status_custom, false)

  asserts.EQ(error_original, error_custom)
end

function tests.attachedInfoIncludedInTrace()
  local badFn = function()
    error_handling.tryWithErrorInfo(
        function() error('this is an error!') end,
        function() return 'some debug info' end)
  end

  error_handling.useCustomTraceback(false)
  local status_original, error_original = _makeError(badFn, debug.traceback)
  asserts.EQ(status_original, false)

  error_handling.useCustomTraceback(true)
  local status_custom, error_custom = _makeError(badFn, debug.traceback)
  asserts.EQ(status_custom, false)

  asserts.NE(error_original, error_custom)
  asserts.hasSubstr(error_custom, 'some debug info')
end

function tests.tryWithErrorInfoPreservesAllReturnValues()
  local function check(...)
    asserts.EQ(select('#', ...), 4)
    local first, second, third, fourth = ...
    asserts.EQ(first, 'first')
    asserts.EQ(second, nil)
    asserts.EQ(third, 'third')
    asserts.EQ(fourth, nil)
  end

  check(error_handling.tryWithErrorInfo(
      function() return 'first', nil, 'third', nil end,
      function() error('should not collect debug info on success') end))
end

function tests.tryWithErrorInfoPreservesNoReturnValues()
  local count = select('#', error_handling.tryWithErrorInfo(
      function() end,
      function() error('should not collect debug info on success') end))
  asserts.EQ(count, 0)
end

function tests.tryWithErrorInfoDoesNotOverwriteGlobalResult()
  local sentinel = {}
  _G.result = sentinel

  local actual = error_handling.tryWithErrorInfo(
      function() return 'ok' end,
      function() return 'unused' end)

  asserts.EQ(actual, 'ok')
  asserts.EQ(_G.result, sentinel)
  _G.result = nil
end

function tests.tracebackDoesNotOverwriteGlobalState()
  local traceinfo_sentinel = {}
  local errorinfo_sentinel = {}
  local trace_sentinel = {}
  _G.traceinfo = traceinfo_sentinel
  _G.errorinfo = errorinfo_sentinel
  _G.trace = trace_sentinel

  error_handling.traceback('test error')

  asserts.EQ(_G.traceinfo, traceinfo_sentinel)
  asserts.EQ(_G.errorinfo, errorinfo_sentinel)
  asserts.EQ(_G.trace, trace_sentinel)
  _G.traceinfo = nil
  _G.errorinfo = nil
  _G.trace = nil
end

return test_runner.run(tests)
