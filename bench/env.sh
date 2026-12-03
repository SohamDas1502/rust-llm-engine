#!/bin/sh
# Print the conditions a benchmark ran under (From Tin to Tokens ch. 37:
# "write down the full configuration ... and publish it with the number").
echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "git: $(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty')"
echo "machine: $(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB RAM, $(sysctl -n hw.perflevel0.physicalcpu)P+$(sysctl -n hw.perflevel1.physicalcpu)E cores"
echo "os: macOS $(sw_vers -productVersion)"
echo "rustc: $(rustc --version | cut -d' ' -f2)"
echo "swap: $(sysctl -n vm.swapusage)"
echo "memory: $(memory_pressure | grep 'free percentage')"
echo "on power: $(pmset -g batt | head -1 | sed "s/Now drawing from //")"
