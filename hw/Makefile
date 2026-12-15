# Software build of the kernel model and reference: plain g++ or clang++, no Vitis needed.
#   make test        all 4 precisions x {1,2,3,4} ports x {4,16} byte ports at n = 512
#   make test-full   the 4 precisions at 4096, 4 x 128-bit ports
#   make tb PREC_BITS=4 NPORTS=4 PORT_BYTES=16   one configuration -> build/tb_p4_n4_b16
# Timing printed here is only a sanity check; board numbers are the metric.
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++14 -Wall -Wno-unknown-pragmas -Wno-unused-label -I.
LDFLAGS  ?= -lpthread
PREC_BITS ?= 8
NPORTS    ?= 1
PORT_BYTES ?= 16
ALT_ROWS  ?= 0
RD_ONLY   ?= 0
RD_ROW_STRIDE ?= 1
RD_BEAT_OFFSET ?= 0
KRNL      ?= $(if $(filter 1,$(RD_ONLY)),krnl_rd.cpp,krnl_fc.cpp)
VEC = ../vectors

TB = build/tb_p$(PREC_BITS)_n$(NPORTS)_b$(PORT_BYTES)$(if $(filter 1,$(ALT_ROWS)),_alt,)$(if $(filter 1,$(RD_ONLY)),_rd_s$(RD_ROW_STRIDE)_o$(RD_BEAT_OFFSET),)

tb: $(TB)

$(TB): fc_tb.cpp $(KRNL) fc_ref.cpp fc_params.h fc_ref.h fc_vectors.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -DPREC_BITS=$(PREC_BITS) -DNPORTS=$(NPORTS) -DPORT_BYTES=$(PORT_BYTES) -DALT_ROWS=$(ALT_ROWS) \
	    -DRD_ONLY=$(RD_ONLY) -DRD_ROW_STRIDE=$(RD_ROW_STRIDE) -DRD_BEAT_OFFSET=$(RD_BEAT_OFFSET) \
	    fc_tb.cpp $(KRNL) fc_ref.cpp -o $@ $(LDFLAGS)

test:
	@fail=0; for p in 32 16 8 4; do for np in 1 2 3 4; do for pb in 4 16; do \
	    $(MAKE) -s tb PREC_BITS=$$p NPORTS=$$np PORT_BYTES=$$pb || exit 1; \
	    ./build/tb_p$${p}_n$${np}_b$${pb} $(VEC)/512 512 1 || fail=1; \
	done; done; done; \
	if [ $$fail = 0 ]; then echo "ALL 32 CONFIGURATIONS PASS"; else echo "SOME FAILED"; exit 1; fi

# Alternated rows (ALT_ROWS=1): 4 precisions x {2,3,4} ports x {4,16} byte ports.
# 1 port is identical to the block layout; 3 ports covers a row count not divisible by NPORTS.
test-alt:
	@fail=0; for p in 32 16 8 4; do for np in 2 3 4; do for pb in 4 16; do \
	    $(MAKE) -s tb PREC_BITS=$$p NPORTS=$$np PORT_BYTES=$$pb ALT_ROWS=1 || exit 1; \
	    ./build/tb_p$${p}_n$${np}_b$${pb}_alt $(VEC)/512 512 1 || fail=1; \
	done; done; done; \
	if [ $$fail = 0 ]; then echo "ALL 24 ALTERNATED-ROW CONFIGURATIONS PASS"; else echo "SOME FAILED"; exit 1; fi

# Compute-free read probe (krnl_rd.cpp), 4 precisions x {1,2,4} ports x
# row stride {1,7} x base offset {0,3 beats}.  7 is coprime with 512, 256 and 128 rows.
test-rd:
	@fail=0; for p in 32 16 8 4; do for np in 1 2 4; do for st in 1 7; do for off in 0 3; do \
	    $(MAKE) -s tb PREC_BITS=$$p NPORTS=$$np PORT_BYTES=16 RD_ONLY=1 RD_ROW_STRIDE=$$st RD_BEAT_OFFSET=$$off || exit 1; \
	    ./build/tb_p$${p}_n$${np}_b16_rd_s$${st}_o$${off} $(VEC)/512 512 1 || fail=1; \
	done; done; done; done; \
	if [ $$fail = 0 ]; then echo "ALL 48 READ-ONLY CONFIGURATIONS PASS"; else echo "SOME FAILED"; exit 1; fi

# ARM readers alongside the kernel: the reader-thread logic, with a fake kernel (no OpenCL).
test-conc:
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -DPREC_BITS=8 -DNPORTS=1 -DPORT_BYTES=16 fc_concurrent_test.cpp fc_ref.cpp -o build/tb_conc $(LDFLAGS)
	./build/tb_conc $(VEC)/512 512

test-full:
	@for p in 32 16 8 4; do \
	    $(MAKE) -s tb PREC_BITS=$$p NPORTS=4 PORT_BYTES=16 || exit 1; \
	    ./build/tb_p$${p}_n4_b16 $(VEC)/4096 4096 1 || exit 1; \
	done

clean:
	rm -rf build
