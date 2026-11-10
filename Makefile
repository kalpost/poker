CXX      := g++
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -pedanticSRCS := main.cpp equity_engine.cpp bayesian_range.cpp decision_engine.cpp
OBJS := $(SRCS:.cpp=.o)
TARGET := poker_engine.PHONY: all run cleanall: $(TARGET)$(TARGET):$(SRCS) poker_types.hpp equity_engine.hpp bayesian_range.hpp decision_engine.hpp
$(CXX)$(CXXFLAGS) -o $(TARGET)$(SRCS)run: $(TARGET)
./$(TARGET)clean:
rm -f $(TARGET)$(OBJS)