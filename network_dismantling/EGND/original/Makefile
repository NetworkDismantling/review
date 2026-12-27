# The folder with config.h, that has the parameters. The program is written there
CONFIG ?= .
CXX ?= g++

# Without contractions, the rounding does not depend on the processor
FLAGS=-O3 -ffp-contract=off -std=gnu++11 -w

$(CONFIG)/EnsembleGND: EnsembleGND.cpp $(CONFIG)/config.h
	${CXX} ${FLAGS} -I$(CONFIG) EnsembleGND.cpp -o $@
