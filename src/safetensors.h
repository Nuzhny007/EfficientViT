//Based on safetensors.cpp from Carson Poole
#pragma once

// Arbitrary but reasonable limits; change them if you so desire.
#define SAFETENSORS_MAX_DIM 8
#define SAFETENSORS_MAX_TENSORS 2048
#define SAFETENSORS_MAX_FILE_SIZE (2ULL << 40) // 2 TiB
#define SAFETENSORS_MAX_STRING_SIZE 2048
#define SAFETENSORS_MAX_HEADER_SIZE (64ULL << 20) // 64 MiB
#define SAFETENSORS_MAX_METADATA_SIZE SAFETENSORS_MAX_HEADER_SIZE

#include "TorchHeader.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace safetensors
{

	// Exception class
	class SafetensorsException : public std::runtime_error
	{
	public:
		explicit SafetensorsException(const std::string& message) : std::runtime_error(message) {}
	};

	// Struct definitions
	struct TensorInfo
	{
		std::string dtype;
		std::vector<int64_t> shape;
		std::array<size_t, 2> data_offsets;
	};

	///Разобранный заголовок файла .safetensors.
	struct FileHeader
	{
		uint64_t header_size = 0;
		uint64_t data_start = 0;	// 8 + header_size
		uint64_t file_size = 0;
		std::unordered_map<std::string, TensorInfo> tensors;
	};

	// Function declarations
	inline torch::ScalarType get_torch_dtype(const std::string& dtype_str);
	inline std::string get_safetensors_dtype(torch::ScalarType dtype);
	inline void validate_string_length(const std::string& str, const std::string& context);
	inline bool is_big_endian();

	template <typename T>
	inline T swap_endian(T u);

	inline size_t scalar_element_size(torch::ScalarType dtype)
	{
		switch (dtype)
		{
			case torch::kBool:
			case torch::kUInt8:
			case torch::kInt8:
				return 1;
			case torch::kUInt16:
			case torch::kInt16:
			case torch::kFloat16:
			case torch::kBFloat16:
				return 2;
			case torch::kUInt32:
			case torch::kInt32:
			case torch::kFloat32:
				return 4;
			case torch::kUInt64:
			case torch::kInt64:
			case torch::kFloat64:
				return 8;
			default:
				throw SafetensorsException("Unsupported dtype");
		}
	}

	inline uint64_t tensor_nbytes(const TensorInfo& info)
	{
		uint64_t numel = 1;
		for (const auto dim : info.shape)
		{
			if (dim < 0)
				throw SafetensorsException("Negative dimension in tensor shape");
			const uint64_t d = static_cast<uint64_t>(dim);
			if (d != 0 && numel > std::numeric_limits<uint64_t>::max() / d)
				throw SafetensorsException("Tensor size overflow");
			numel *= d;
		}

		const uint64_t element_size = static_cast<uint64_t>(scalar_element_size(get_torch_dtype(info.dtype)));
		if (element_size != 0 && numel > std::numeric_limits<uint64_t>::max() / element_size)
			throw SafetensorsException("Tensor size overflow");
		return numel * element_size;
	}

	// Class definitions
	class SimpleJSONParser
	{
	private:
		const char* json;
		size_t size;
		size_t pos;

		[[noreturn]] void error(const std::string& message) const
		{
			throw SafetensorsException("safetensors header: " + message + " at offset " + std::to_string(pos));
		}

		char peek() const
		{
			if (pos >= size)
				error("unexpected end of header");
			return json[pos];
		}

		inline void skipWhitespace()
		{
			while (pos < size && (json[pos] == ' ' || json[pos] == '\n' || json[pos] == '\r' || json[pos] == '\t'))
				pos++;
		}

		inline void expect(char c)
		{
			skipWhitespace();
			if (pos >= size || json[pos] != c)
				error(std::string("expected '") + c + "'");
			pos++;
		}

		inline void expectLiteral(const char* literal)
		{
			const size_t len = std::strlen(literal);
			if (pos + len > size || std::memcmp(json + pos, literal, len) != 0)
				error(std::string("expected '") + literal + "'");
			pos += len;
		}

		static void appendUtf8(std::string& out, unsigned int codepoint)
		{
			if (codepoint <= 0x7F)
			{
				out += static_cast<char>(codepoint);
			}
			else if (codepoint <= 0x7FF)
			{
				out += static_cast<char>(0xC0 | (codepoint >> 6));
				out += static_cast<char>(0x80 | (codepoint & 0x3F));
			}
			else if (codepoint <= 0xFFFF)
			{
				out += static_cast<char>(0xE0 | (codepoint >> 12));
				out += static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
				out += static_cast<char>(0x80 | (codepoint & 0x3F));
			}
			else
			{
				out += static_cast<char>(0xF0 | (codepoint >> 18));
				out += static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F));
				out += static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
				out += static_cast<char>(0x80 | (codepoint & 0x3F));
			}
		}

		unsigned int parseHex4()
		{
			if (pos + 4 > size)
				error("truncated \\u escape");
			unsigned int value = 0;
			for (int i = 0; i < 4; i++)
			{
				const char c = json[pos++];
				value <<= 4;
				if (c >= '0' && c <= '9')
					value |= static_cast<unsigned int>(c - '0');
				else if (c >= 'a' && c <= 'f')
					value |= static_cast<unsigned int>(c - 'a' + 10);
				else if (c >= 'A' && c <= 'F')
					value |= static_cast<unsigned int>(c - 'A' + 10);
				else
					error("invalid hex digit in \\u escape");
			}
			return value;
		}

		inline std::string parseString()
		{
			skipWhitespace();
			if (pos >= size || json[pos] != '"')
				error("expected string");
			pos++; // Skip opening quote

			std::string result;
			while (true)
			{
				if (pos >= size)
					error("unterminated string");
				const char c = json[pos++];
				if (c == '"')
					break;
				if (c == '\\')
				{
					if (pos >= size)
						error("truncated escape sequence");
					const char e = json[pos++];
					switch (e)
					{
						case '"': result += '"'; break;
						case '\\': result += '\\'; break;
						case '/': result += '/'; break;
						case 'b': result += '\b'; break;
						case 'f': result += '\f'; break;
						case 'n': result += '\n'; break;
						case 'r': result += '\r'; break;
						case 't': result += '\t'; break;
						case 'u':
						{
							unsigned int codepoint = parseHex4();
							//Surrogate pair
							if (codepoint >= 0xD800 && codepoint <= 0xDBFF && pos + 6 <= size &&
								json[pos] == '\\' && json[pos + 1] == 'u')
							{
								pos += 2;
								const unsigned int low = parseHex4();
								if (low >= 0xDC00 && low <= 0xDFFF)
									codepoint = 0x10000 + ((codepoint - 0xD800) << 10) + (low - 0xDC00);
								else
									codepoint = 0xFFFD;
							}
							else if (codepoint >= 0xD800 && codepoint <= 0xDFFF)
							{
								codepoint = 0xFFFD;
							}
							appendUtf8(result, codepoint);
							break;
						}
						default:
							error("invalid escape sequence");
					}
				}
				else
				{
					result += c;
				}

				if (result.size() > SAFETENSORS_MAX_STRING_SIZE)
					error("string exceeds maximum allowed length");
			}

			return result;
		}

		int64_t parseInteger()
		{
			skipWhitespace();
			bool negative = false;
			if (pos < size && json[pos] == '-')
			{
				negative = true;
				pos++;
			}

			if (pos >= size || !std::isdigit(static_cast<unsigned char>(json[pos])))
				error("expected integer");

			uint64_t value = 0;
			while (pos < size && std::isdigit(static_cast<unsigned char>(json[pos])))
			{
				const uint64_t digit = static_cast<uint64_t>(json[pos] - '0');
				if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10)
					error("integer overflow");
				value = value * 10 + digit;
				pos++;
			}

			if (negative)
			{
				if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1)
					error("integer overflow");
				if (value == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1)
					return std::numeric_limits<int64_t>::min();
				return -static_cast<int64_t>(value);
			}

			if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
				error("integer overflow");
			return static_cast<int64_t>(value);
		}

		inline std::vector<int64_t> parseArray()
		{
			std::vector<int64_t> result;
			expect('[');
			skipWhitespace();
			if (peek() == ']')
			{
				pos++;
				return result;
			}

			while (true)
			{
				result.push_back(parseInteger());
				if (result.size() > SAFETENSORS_MAX_DIM)
					error("tensor dimension exceeds maximum allowed");
				skipWhitespace();
				if (peek() == ',')
				{
					pos++;
					continue;
				}
				expect(']');
				break;
			}
			return result;
		}

		inline std::array<size_t, 2> parseDataOffsets()
		{
			expect('[');
			const int64_t begin = parseInteger();
			expect(',');
			const int64_t end = parseInteger();
			expect(']');

			if (begin < 0 || end < 0)
				error("negative data offset");
			if (end < begin)
				error("data offset end is less than begin");

			return { static_cast<size_t>(begin), static_cast<size_t>(end) };
		}

		void skipValue(int depth)
		{
			if (depth > 64)
				error("JSON nesting is too deep");

			skipWhitespace();
			const char c = peek();
			if (c == '"')
			{
				parseString();
				return;
			}
			if (c == '{')
			{
				pos++;
				skipWhitespace();
				if (peek() == '}')
				{
					pos++;
					return;
				}
				while (true)
				{
					parseString();
					expect(':');
					skipValue(depth + 1);
					skipWhitespace();
					if (peek() == ',')
					{
						pos++;
						continue;
					}
					expect('}');
					break;
				}
				return;
			}
			if (c == '[')
			{
				pos++;
				skipWhitespace();
				if (peek() == ']')
				{
					pos++;
					return;
				}
				while (true)
				{
					skipValue(depth + 1);
					skipWhitespace();
					if (peek() == ',')
					{
						pos++;
						continue;
					}
					expect(']');
					break;
				}
				return;
			}
			if (c == 't')
			{
				expectLiteral("true");
				return;
			}
			if (c == 'f')
			{
				expectLiteral("false");
				return;
			}
			if (c == 'n')
			{
				expectLiteral("null");
				return;
			}
			if (c == '-' || std::isdigit(static_cast<unsigned char>(c)))
			{
				pos++;
				while (pos < size)
				{
					const char n = json[pos];
					if (std::isdigit(static_cast<unsigned char>(n)) || n == '.' || n == 'e' || n == 'E' || n == '+' || n == '-')
						pos++;
					else
						break;
				}
				return;
			}
			error("unexpected character");
		}

		inline TensorInfo parseTensorInfo()
		{
			TensorInfo info;
			bool has_dtype = false;
			bool has_shape = false;
			bool has_offsets = false;

			expect('{');
			skipWhitespace();
			if (peek() == '}')
				error("empty tensor info");

			while (true)
			{
				skipWhitespace();
				const std::string key = parseString();
				expect(':');

				if (key == "dtype")
				{
					info.dtype = parseString();
					has_dtype = true;
				}
				else if (key == "shape")
				{
					info.shape = parseArray();
					has_shape = true;
				}
				else if (key == "data_offsets")
				{
					info.data_offsets = parseDataOffsets();
					has_offsets = true;
				}
				else
				{
					skipValue(0);
				}

				skipWhitespace();
				if (peek() == ',')
				{
					pos++;
					continue;
				}
				expect('}');
				break;
			}

			if (!has_dtype || !has_shape || !has_offsets)
				error("incomplete tensor info (dtype, shape and data_offsets are required)");
			return info;
		}

	public:
		inline SimpleJSONParser(const char* json_str, size_t json_size) : json(json_str), size(json_size), pos(0) {}

		inline std::unordered_map<std::string, TensorInfo> parse()
		{
			std::unordered_map<std::string, TensorInfo> result;
			expect('{');
			skipWhitespace();
			if (peek() == '}')
			{
				pos++;
				return result;
			}

			while (true)
			{
				skipWhitespace();
				const std::string key = parseString();
				expect(':');

				if (key == "__metadata__")
				{
					//Metadata is optional and not used by this loader.
					skipValue(0);
				}
				else
				{
					if (result.size() >= SAFETENSORS_MAX_TENSORS)
						error("number of tensors exceeds maximum allowed");
					result.emplace(key, parseTensorInfo());
				}

				skipWhitespace();
				if (peek() == ',')
				{
					pos++;
					skipWhitespace();
					if (peek() == '}')
					{
						pos++;
						break;
					}
					continue;
				}
				expect('}');
				break;
			}
			return result;
		}
	};

	// Function implementations
	inline torch::ScalarType get_torch_dtype(const std::string& dtype_str)
	{
		static const std::unordered_map<std::string, torch::ScalarType> dtype_map = {
				{"BOOL", torch::kBool},
				{"U8", torch::kUInt8},
				{"I8", torch::kInt8},
				{"U16", torch::kUInt16},
				{"I16", torch::kInt16},
				{"U32", torch::kUInt32},
				{"I32", torch::kInt32},
				{"U64", torch::kUInt64},
				{"I64", torch::kInt64},
				{"F16", torch::kFloat16},
				{"BF16", torch::kBFloat16},
				{"F32", torch::kFloat32},
				{"F64", torch::kFloat64} };

		auto it = dtype_map.find(dtype_str);
		if (it != dtype_map.end())
		{
			return it->second;
		}
		throw SafetensorsException("Unknown dtype: " + dtype_str);
	}

	inline std::string get_safetensors_dtype(torch::ScalarType dtype)
	{
		static const std::unordered_map<torch::ScalarType, std::string> dtype_map = {
				{torch::kBool, "BOOL"},
				{torch::kUInt8, "U8"},
				{torch::kInt8, "I8"},
				{torch::kUInt16, "U16"},
				{torch::kInt16, "I16"},
				{torch::kUInt32, "U32"},
				{torch::kInt32, "I32"},
				{torch::kUInt64, "U64"},
				{torch::kInt64, "I64"},
				{torch::kFloat16, "F16"},
				{torch::kBFloat16, "BF16"},
				{torch::kFloat32, "F32"},
				{torch::kFloat64, "F64"} };

		auto it = dtype_map.find(dtype);
		if (it != dtype_map.end())
		{
			return it->second;
		}
		throw SafetensorsException("Unsupported dtype");
	}

	inline std::unordered_map<std::string, TensorInfo> parse_safetensors_header_info(const char* data, size_t size)
	{
		if (size < 8)
			throw SafetensorsException("Invalid file size");

		uint64_t header_size;
		std::memcpy(&header_size, data, sizeof(uint64_t));
		if (is_big_endian())
			header_size = swap_endian(header_size);

		if (header_size > size - 8)
			throw SafetensorsException("Invalid header size");
		if (header_size > SAFETENSORS_MAX_HEADER_SIZE)
			throw SafetensorsException("Header size exceeds maximum allowed size");

		SimpleJSONParser parser(data + 8, static_cast<size_t>(header_size));
		return parser.parse();
	}

	///Читает и валидирует заголовок файла .safetensors, не загружая данные тензоров.
	inline FileHeader read_safetensors_header(const std::string& filename)
	{
		std::ifstream file(filename, std::ios::binary | std::ios::ate);
		if (!file)
			throw SafetensorsException("Failed to open file: " + filename);

		const std::streamoff end = file.tellg();
		if (end < 8)
			throw SafetensorsException("Invalid file size: " + filename);

		FileHeader header;
		header.file_size = static_cast<uint64_t>(end);
		if (header.file_size > SAFETENSORS_MAX_FILE_SIZE)
			throw SafetensorsException("File size exceeds maximum allowed size");

		file.seekg(0, std::ios::beg);
		uint64_t header_size = 0;
		file.read(reinterpret_cast<char*>(&header_size), sizeof(uint64_t));
		if (!file)
			throw SafetensorsException("Failed to read header size: " + filename);
		if (is_big_endian())
			header_size = swap_endian(header_size);

		if (header_size > header.file_size - 8)
			throw SafetensorsException("Invalid header size: " + filename);
		if (header_size > SAFETENSORS_MAX_HEADER_SIZE)
			throw SafetensorsException("Header size exceeds maximum allowed size: " + filename);

		std::string header_json(static_cast<size_t>(header_size), '\0');
		file.read(header_json.data(), static_cast<std::streamsize>(header_json.size()));
		if (!file)
			throw SafetensorsException("Failed to read header: " + filename);

		SimpleJSONParser parser(header_json.data(), header_json.size());
		header.header_size = header_size;
		header.data_start = 8 + header_size;
		header.tensors = parser.parse();

		if (header.tensors.size() > SAFETENSORS_MAX_TENSORS)
			throw SafetensorsException("Number of tensors exceeds maximum allowed");

		const uint64_t data_size = header.file_size - header.data_start;
		for (const auto& [name, info] : header.tensors)
		{
			validate_string_length(name, "Tensor name");
			if (info.shape.size() > SAFETENSORS_MAX_DIM)
				throw SafetensorsException("Tensor dimension exceeds maximum allowed: " + name);
			if (info.data_offsets[1] < info.data_offsets[0])
				throw SafetensorsException("Invalid data offsets for tensor: " + name);
			if (info.data_offsets[1] > data_size)
				throw SafetensorsException("Tensor data is out of file bounds: " + name);

			const uint64_t nbytes = tensor_nbytes(info);
			const uint64_t available = static_cast<uint64_t>(info.data_offsets[1] - info.data_offsets[0]);
			if (nbytes > available)
				throw SafetensorsException("Tensor data is truncated: " + name);
		}

		return header;
	}

	///Последовательно читает все тензоры файла. На каждый тензор выделяется
	///временный CPU-тензор, который передаётся в callback и затем освобождается,
	///поэтому пиковая память не зависит от общего размера файла.
	inline void read_safetensors_tensors(
		const std::string& filename,
		const FileHeader& header,
		const std::function<void(const std::string&, const TensorInfo&, torch::Tensor&&)>& callback)
	{
		std::ifstream file(filename, std::ios::binary);
		if (!file)
			throw SafetensorsException("Failed to open file: " + filename);

		for (const auto& [name, info] : header.tensors)
		{
			const torch::ScalarType dtype = get_torch_dtype(info.dtype);
			auto options = torch::TensorOptions().dtype(dtype).device(torch::kCPU);
			torch::Tensor cpu_tensor = torch::empty(info.shape, options);

			const uint64_t nbytes = static_cast<uint64_t>(cpu_tensor.numel()) *
				static_cast<uint64_t>(cpu_tensor.element_size());
			if (nbytes > 0)
			{
				const uint64_t file_offset = header.data_start + info.data_offsets[0];
				file.seekg(static_cast<std::streamoff>(file_offset), std::ios::beg);
				if (!file)
					throw SafetensorsException("Failed to seek to tensor data: " + name);
				file.read(static_cast<char*>(cpu_tensor.data_ptr()), static_cast<std::streamsize>(nbytes));
				if (!file || file.gcount() != static_cast<std::streamsize>(nbytes))
					throw SafetensorsException("Failed to read tensor data: " + name);
			}

			const size_t element_size = cpu_tensor.element_size();
			if (is_big_endian() && element_size > 1)
			{
				char* data_ptr = static_cast<char*>(cpu_tensor.data_ptr());
				for (int64_t i = 0; i < cpu_tensor.numel(); i++)
					std::reverse(data_ptr + i * element_size, data_ptr + (i + 1) * element_size);
			}

			callback(name, info, std::move(cpu_tensor));
		}
	}

	inline std::unordered_map<std::string, torch::Tensor> load_safetensors(const std::string& filename, torch::Device device)
	{
		const FileHeader header = read_safetensors_header(filename);
		std::unordered_map<std::string, torch::Tensor> tensors;
		tensors.reserve(header.tensors.size());

		read_safetensors_tensors(filename, header,
			[&](const std::string& name, const TensorInfo&, torch::Tensor&& cpu_tensor)
			{
				if (device.type() == torch::kCPU)
					tensors.emplace(name, std::move(cpu_tensor));
				else
					tensors.emplace(name, cpu_tensor.to(device));
			});

		return tensors;
	}

	inline void validate_string_length(const std::string& str, const std::string& context)
	{
		if (str.length() > SAFETENSORS_MAX_STRING_SIZE)
		{
			throw SafetensorsException(context + " exceeds maximum allowed length");
		}
	}

	inline bool is_big_endian()
	{
		union
		{
			uint32_t i;
			char c[4];
		} bint = { 0x01020304 };

		return bint.c[0] == 1;
	}

	template <typename T>
	inline T swap_endian(T u)
	{
		static_assert(CHAR_BIT == 8, "CHAR_BIT != 8");

		union
		{
			T u;
			unsigned char u8[sizeof(T)];
		} source, dest;

		source.u = u;

		for (size_t k = 0; k < sizeof(T); k++)
			dest.u8[k] = source.u8[sizeof(T) - k - 1];

		return dest.u;
	}

	inline void save_safetensors(const std::unordered_map<std::string, torch::Tensor>& tensors, const std::string& filename, const std::unordered_map<std::string, std::string>& metadata = {})
	{
		if (tensors.size() > SAFETENSORS_MAX_TENSORS)
			throw SafetensorsException("Number of tensors exceeds maximum allowed");

		std::string header_json = "{";
		std::vector<char> data_buffer;
		size_t current_offset = 0;

		if (!metadata.empty())
		{
			header_json += "\"__metadata__\":{";
			bool first_meta = true;
			for (const auto& [key, value] : metadata)
			{
				validate_string_length(key, "Metadata key");
				validate_string_length(value, "Metadata value");

				if (!first_meta)
					header_json += ",";
				header_json += "\"" + key + "\":\"" + value + "\"";
				first_meta = false;
			}
			header_json += "},";
		}

		for (const auto& [name, tensor] : tensors)
		{
			validate_string_length(name, "Tensor name");

			auto cpu_tensor = tensor.to(torch::kCPU).contiguous();

			if (is_big_endian() && cpu_tensor.element_size() > 1)
			{
				auto data_ptr = static_cast<char*>(cpu_tensor.data_ptr());
				for (int64_t i = 0; i < cpu_tensor.numel(); i++)
					std::reverse(data_ptr + i * cpu_tensor.element_size(), data_ptr + (i + 1) * cpu_tensor.element_size());
			}

			if (cpu_tensor.dim() > SAFETENSORS_MAX_DIM)
				throw SafetensorsException("Tensor dimension exceeds maximum allowed");

			auto dtype = get_safetensors_dtype(cpu_tensor.scalar_type());
			auto shape = cpu_tensor.sizes().vec();
			size_t tensor_size = cpu_tensor.numel() * cpu_tensor.element_size();

			if (header_json.length() > 1)
				header_json += ",";
			header_json += "\"" + name + "\":{";
			header_json += "\"dtype\":\"" + dtype + "\",";
			header_json += "\"shape\":[";
			for (size_t i = 0; i < shape.size(); ++i)
			{
				if (i > 0)
					header_json += ",";
				header_json += std::to_string(shape[i]);
			}
			header_json += "],";
			header_json += "\"data_offsets\":[" + std::to_string(current_offset) + "," + std::to_string(current_offset + tensor_size) + "]";
			header_json += "}";

			const char* tensor_data = static_cast<const char*>(cpu_tensor.data_ptr());
			data_buffer.insert(data_buffer.end(), tensor_data, tensor_data + tensor_size);

			current_offset += tensor_size;
		}

		header_json += "}";
		const uint64_t header_size = header_json.size();

		if (header_size > SAFETENSORS_MAX_HEADER_SIZE)
			throw SafetensorsException("Header size exceeds maximum allowed size");

		if (8 + header_size + data_buffer.size() > SAFETENSORS_MAX_FILE_SIZE)
			throw SafetensorsException("Total file size exceeds maximum allowed size");

		std::ofstream file(filename, std::ios::binary);
		if (!file)
			throw SafetensorsException("Failed to open file for writing: " + filename);

		uint64_t little_endian_header_size = header_size;
		if (is_big_endian())
			little_endian_header_size = swap_endian(header_size);
		file.write(reinterpret_cast<const char*>(&little_endian_header_size), sizeof(uint64_t));

		file.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));

		file.write(data_buffer.data(), static_cast<std::streamsize>(data_buffer.size()));

		if (!file)
			throw SafetensorsException("Failed to write to file: " + filename);
	}

} // namespace safetensors
